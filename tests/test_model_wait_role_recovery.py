"""Wait recovery follows current attempts and preserves other fallback settings."""

import copy
import json
import subprocess
from pathlib import Path


NODE_BIN = str(Path.home() / ".claudexor" / "node" / "bin" / "node") if (Path.home() / ".claudexor" / "node" / "bin" / "node").exists() else "node"

import pytest

from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, apply_model_role_override
from tests.test_llm_claudexor import setup as subscription_transport
from tests.test_model_wait import live_wait as wait_fixture, _action_for

setup = subscription_transport
live_wait = wait_fixture


@pytest.mark.parametrize("shared_local", [False, True])
def test_fallback_persistence_keeps_shared_local_and_other_rows(shared_local):
    initial = {"OUROBOROS_MODEL_FALLBACKS": "first, second, third",
               "USE_LOCAL_FALLBACK": shared_local,
               MODEL_ACCOUNTS_KEY: {"main": "main-pin", "fallback": ["", "", ""]}}
    original = copy.deepcopy(initial)
    saved = apply_model_role_override(initial, role="fallback:1", model="replacement",
                                      credential_profile_id="", use_local=shared_local)
    assert saved["OUROBOROS_MODEL_FALLBACKS"] == "first, replacement, third"
    assert saved["USE_LOCAL_FALLBACK"] is shared_local
    assert json.loads(saved[MODEL_ACCOUNTS_KEY]) == initial[MODEL_ACCOUNTS_KEY]
    with pytest.raises(ValueError, match="Local applies to all fallbacks"):
        apply_model_role_override(initial, role="fallback:1", model="replacement",
                                  credential_profile_id="", use_local=not shared_local)
    assert initial == original


def test_fallback_account_persistence_does_not_author_an_absent_group_local_key():
    initial = {"OUROBOROS_MODEL_FALLBACKS": "claudexor::codex=first, claudexor::codex=second",
               MODEL_ACCOUNTS_KEY: {"fallback": ["first-pin", "second-pin"]}}
    saved = apply_model_role_override(initial, role="fallback:1", model="claudexor::codex=replacement",
                                      credential_profile_id="new-pin", use_local=False)
    assert "USE_LOCAL_FALLBACK" not in saved
    assert json.loads(saved[MODEL_ACCOUNTS_KEY])["fallback"] == ["first-pin", "new-pin"]


def test_fallback_local_change_remains_task_only_through_real_decision(live_wait, monkeypatch):
    from ouroboros import config, model_wait
    from ouroboros.task_results import load_task_result

    root, _, _, controller, _, decide = live_wait
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    initial = {"OUROBOROS_MODEL_FALLBACKS": "first, second", "USE_LOCAL_FALLBACK": False}
    (root / "settings.json").write_text(json.dumps(initial))
    original = (root / "settings.json").read_bytes()
    row = {"wait_id": "fallback-wait", "revision": 1, "task_attempt": 1,
           "state": "waiting", "role": "fallback:1"}
    model_wait.mutate_wait(root, "task-one", row["wait_id"], lambda _: row)
    controller.waits[row["wait_id"]] = dict(row)
    body = _action_for({**row, "task_id": "task-one"}, "switch", model="replacement",
                       credential_profile_id="", use_local=True, persist_role=True)
    refused = decide(body)
    assert refused.status_code == 400
    assert json.loads(refused.body)["reason_code"] == "invalid_role_update"
    assert "pending_action" not in load_task_result(root, "task-one")["model_waits"][row["wait_id"]]
    accepted = decide({**body, "persist_role": False})
    assert accepted.status_code == 202 and json.loads(accepted.body)["saved"] is False
    controller._drain_controls()
    assert controller.waits[row["wait_id"]]["_action"]["use_local"] is True
    assert (root / "settings.json").read_bytes() == original


@pytest.mark.parametrize("where", ["running", "pending"])
def test_current_attempt_projection_hides_historical_wait_in_real_js(tmp_path, monkeypatch, where):
    from ouroboros.gateway import state
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import queue
    from supervisor.task_model_wait import model_waiting

    old = {"wait_id": "old-wait", "revision": 1, "task_attempt": 1,
           "role": "light", "reason": "quota", "state": "waiting"}
    task = {"id": "retry-task", "root_task_id": "retry-task", "delegation_role": "root",
            "chat_id": 1, "_attempt": 2, "model_waits": {old["wait_id"]: old}}
    write_task_result(tmp_path, task["id"], "running", task_attempt=1, model_waits=task["model_waits"])
    meta = {"task": task, "attempt": 2, "started_at": 1}
    monkeypatch.setattr(queue, "RUNNING", {task["id"]: meta} if where == "running" else {})
    monkeypatch.setattr(queue, "PENDING", [task] if where == "pending" else [])
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(state, "_direct_turns_snapshot_safe", lambda **_kwargs: [])
    snapshot = state._chat_activities_snapshot_safe(tmp_path)
    assert len(snapshot) == 1 and snapshot[0]["task_attempt"] == 2
    assert "model_waits" not in snapshot[0]
    retained = load_task_result(tmp_path, task["id"])["model_waits"]
    assert retained == task["model_waits"] == {old["wait_id"]: old}
    assert model_waiting(meta) is False
    result = subprocess.run([
        NODE_BIN, "--input-type=module", "-e",
        "import {createModelWaitController} from './modules/model_wait.js';"
        "let raw=''; for await (const chunk of process.stdin) raw += chunk;"
        "import assert from 'node:assert/strict';"
        "const [activity,history]=JSON.parse(raw);"
        "const view=createModelWaitController({getRecord:()=>null,doc:()=>null});"
        "const id=activity.activity_id;"
        "view.observe(id,history); assert.equal(view.waiting(id),true);"
        "view.observe(id,activity); assert.equal(view.waiting(id),false);"
        "view.observe(id,history); assert.equal(view.waiting(id),false);"
        "view.destroy();",
    ], input=json.dumps([snapshot[0], {"model_waits": retained}]), text=True, capture_output=True,
        cwd=Path(__file__).resolve().parents[1] / "web")
    assert result.returncode == 0, result.stderr


# -- A card's saved role is judged and written against the settings in force (Astra / Carbon r2) -----------------------

def _persist(live_wait, monkeypatch, role, document, **choice):
    """One persisted switch of ``role`` through the real decision handler, on ``document`` saved beside the env."""
    from ouroboros import config, model_wait
    from tests.test_model_wait import _action_for

    root, _, _, controller, _, decide = live_wait
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    (root / "settings.json").write_text(json.dumps(document))
    row = {"wait_id": "wait-" + role.replace(":", "-"), "revision": 1, "task_attempt": 1, "state": "waiting", "role": role}
    model_wait.mutate_wait(root, "task-one", row["wait_id"], lambda _: row)
    controller.waits[row["wait_id"]] = dict(row)
    response = decide(_action_for({**row, "task_id": "task-one"}, "switch", persist_role=True,
                                  **{"credential_profile_id": "", "use_local": False, **choice}))
    return response, json.loads((root / "settings.json").read_text())


def _operator_catalog(target="openai::operator-model"):
    return {"enabled": True, "items": [{"subagent_id": "rev-env", "recommended_use": "Operator reviewer.",
                                        "review_eligible": True, "effort": "high",
                                        "route": {"kind": "api_model", "target_id": target}}]}


def test_a_main_card_saves_the_account_it_chose_even_the_one_in_force(live_wait, monkeypatch):
    """A Main choice pins even the current account. Light keeps following the launch environment."""
    from ouroboros.gateway.owner_authorship import in_force
    from tests.test_model_wait import MODEL

    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "light": "account-b"}))
    response, saved = _persist(live_wait, monkeypatch, "main", {"TOTAL_BUDGET": 10},
                               model=MODEL, credential_profile_id="account-a")
    assert response.status_code == 202 and json.loads(response.body)["saved"] is True
    assert json.loads(saved[MODEL_ACCOUNTS_KEY]) == {"main": "account-a"}

    def accounts():
        value = in_force(saved)[MODEL_ACCOUNTS_KEY]
        return json.loads(value) if isinstance(value, str) else value

    assert accounts() == {"main": "account-a", "light": "account-b"}
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b", "light": "account-c"}))
    assert accounts() == {"main": "account-a", "light": "account-c"}
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    assert accounts() == {"main": "account-a"}



def test_a_main_card_saves_its_auto_account_too(live_wait, monkeypatch):
    """Auto is an account choice as well: chosen while the environment says Auto for Main, it lands with the map, and a
    later environment pin does not take Main over (Astra r3: an empty choice dropped the map from the saved fields)."""
    from ouroboros.gateway.owner_authorship import in_force
    from tests.test_model_wait import MODEL

    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": ""}))
    response, saved = _persist(live_wait, monkeypatch, "main", {"TOTAL_BUDGET": 10}, model=MODEL, credential_profile_id="")
    assert response.status_code == 202 and json.loads(response.body)["saved"] is True
    assert MODEL_ACCOUNTS_KEY in saved
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    accounts = in_force(saved)[MODEL_ACCOUNTS_KEY]
    assert (json.loads(accounts) if isinstance(accounts, str) else accounts).get("main", "") == ""


def test_a_reviewer_card_on_an_old_document_judges_the_document_as_saved(live_wait, monkeypatch):
    """A v6.113.4 document saves its reviewer lanes and catalog blank: the check before the claim reads it as the writer
    does, so the environment's reviewer it names still serves and the switch lands (Astra r3: the check read the factory
    rows the normalized read mints and refused ``reviewer:rev-env`` with a 400)."""
    import pathlib

    document = json.loads((pathlib.Path(__file__).parent / "fixtures" / "nminus1" / "settings_v6.113.4.json").read_text(
        encoding="utf-8"))
    assert document["OUROBOROS_REVIEWER_SLOTS"] == "" and document["OUROBOROS_SUBAGENTS"] == ""
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps(_operator_catalog()))
    response, saved = _persist(live_wait, monkeypatch, "reviewer:rev-env", document, model="openai::replacement-model")
    assert response.status_code == 202, response.body
    catalog = json.loads(saved["OUROBOROS_SUBAGENTS"]) if isinstance(saved["OUROBOROS_SUBAGENTS"], str) else saved["OUROBOROS_SUBAGENTS"]
    assert next(item for item in catalog["items"] if item["subagent_id"] == "rev-env")["route"]["target_id"] == (
        "openai::replacement-model")

@pytest.mark.parametrize("where", ["environment", "never_saved"])
def test_a_reviewer_card_saves_onto_the_catalog_in_force(live_wait, monkeypatch, where):
    """The reviewer row the card names may live only in the environment's catalog or in the factory catalog a
    never-configured install reads: the persisted switch lands on that row instead of refusing it (Carbon r2)."""
    from ouroboros import config

    monkeypatch.delenv("OUROBOROS_SUBAGENTS", raising=False)
    if where == "environment":
        monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps(_operator_catalog()))
        row_id = "rev-env"
    else:
        monkeypatch.setattr(config, "SETTINGS_PATH", live_wait[0] / "settings.json")
        (live_wait[0] / "settings.json").write_text(json.dumps({"TOTAL_BUDGET": 10}))
        catalog = config.load_settings()["OUROBOROS_SUBAGENTS"]
        catalog = json.loads(catalog) if isinstance(catalog, str) else catalog
        row_id = next(item["subagent_id"] for item in catalog["items"] if item.get("review_eligible"))
    response, saved = _persist(live_wait, monkeypatch, f"reviewer:{row_id}", {"TOTAL_BUDGET": 10},
                               model="openai::replacement-model")
    assert response.status_code == 202, response.body
    catalog = json.loads(saved["OUROBOROS_SUBAGENTS"]) if isinstance(saved["OUROBOROS_SUBAGENTS"], str) else saved["OUROBOROS_SUBAGENTS"]
    row = next(item for item in catalog["items"] if item["subagent_id"] == row_id)
    assert row["route"]["target_id"] == "openai::replacement-model"


def test_a_fallback_card_keeps_the_shared_locality_the_environment_sets(live_wait, monkeypatch):
    """With ``USE_LOCAL_FALLBACK`` set by the environment, a card keeping that shared locality saves its chain entry
    (Astra / Carbon r2: the check read the bare default and refused it)."""
    monkeypatch.setenv("USE_LOCAL_FALLBACK", "true")
    response, saved = _persist(live_wait, monkeypatch, "fallback:1", {"OUROBOROS_MODEL_FALLBACKS": "first, second"},
                               model="replacement", use_local=True)
    assert response.status_code == 202, response.body
    assert saved["OUROBOROS_MODEL_FALLBACKS"] == "first, replacement" and "USE_LOCAL_FALLBACK" not in saved
