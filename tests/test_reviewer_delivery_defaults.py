"""#1334 / #1116 / #1335: reviewer delivery defaults and the one-time notices.

A pool row's saved ``delivery`` is the one ``retrieves`` fact every consumer
reads (F8), the triad consumer hands a native row the compact work order rather
than the assembled packet, a compatible-only install reviews on Main (the
factory pool rows), and an upgraded install hears once, factually, about any
finite task limit it still runs under. The pool's own delivery/order/quorum
tests live in ``tests/test_review_pool.py``.
"""

from __future__ import annotations

from tests import _dialogue as dialogue_test

import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros import reviewer_slot_config as rsc
from tests.test_owner_settings_write_seam import isolated_settings  # noqa: F401  (fixture)


@pytest.fixture
def clean_env(monkeypatch):
    for key in ("OUROBOROS_SUBAGENTS", "OUROBOROS_REVIEW_MODELS", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_BASE_URL", "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT",
                "MINIMAX_API_KEY", "DEEPSEEK_API_KEY", "ZAI_API_KEY", "AIMLAPI_API_KEY", "CLOUDRU_FOUNDATION_MODELS_API_KEY",
                "GIGACHAT_CREDENTIALS", "USE_LOCAL_MAIN"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


# --- the saved delivery field --------------------------------------------------------


def test_the_triad_multi_model_row_runs_its_native_delivery(monkeypatch, tmp_path):
    """The commit/skill triad consumer hands a native row the compact work order
    and the native episode — never the assembled packet messages."""
    import ouroboros.review_substrate as rs
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools import review as review_module
    from ouroboros.tools import review_multi_model as rmm

    seen = []

    def run(request, *, slots, **_kw):
        seen.append((request, slots[0]))
        return SimpleNamespace(actors=[{"slot_id": slots[0].slot_id, "status": "ok", "raw_text": "[]"}])

    monkeypatch.setattr(rs, "run_review_request", run)
    monkeypatch.setattr(review_module, "review_drive_root", lambda ctx: tmp_path)
    plan = {"slot_ids": ["n"], "subagent_ids": [""], "retrieves": [True], "session_profiles": [""],
            "efforts": [""], "session_targets": [""], "use_local": [False]}
    asyncio.run(rmm._multi_model_review_async(
        "content", "", ["m/one"], None, routes=[ReviewRouteKind.API_CHAT], row_plan=plan,
        session_task="WORK ORDER", session_root="/repo"))
    (request, slot), = seen
    assert slot.native_retrieval and request.messages == [] and request.session_task.startswith("WORK ORDER")


def test_a_pool_rows_delivery_is_native_unless_the_row_says_packet(monkeypatch, isolated_settings):  # noqa: F811
    """The catalog's reading of delivery, through the owner's save and the pool's own
    endpoint: an api row saved without ``delivery`` reads natively (the catalog
    default — the lane reader's packet default does not carry over); a row saved
    with ``delivery: packet`` packs the brief; a session row always reads (F8)."""
    from starlette.testclient import TestClient

    from ouroboros import server_maintenance
    from ouroboros.gateway import settings as settings_mod
    from tests.test_owner_settings_write_seam import _settings_app

    catalog = {"enabled": True, "items": [
        {"subagent_id": "bare", "recommended_use": "Reads the work itself.", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-sol"}},
        {"subagent_id": "packed", "recommended_use": "Reads the brief.", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-luna"}, "delivery": "packet"},
        {"subagent_id": "session", "recommended_use": "Reads the repository.", "review_eligible": True,
         "route": {"kind": "agent_session", "target_id": "cursor=gpt-5.6-sol-xhigh"}},
    ]}
    saved = TestClient(_settings_app(monkeypatch, isolated_settings)).post(
        "/api/settings", json={"OUROBOROS_SUBAGENTS": catalog})
    assert saved.status_code == 200, saved.text
    stored = json.loads(isolated_settings.read_text(encoding="utf-8"))["OUROBOROS_SUBAGENTS"]
    assert "delivery" not in json.loads(stored)["items"][0], "an absent field stays absent on disk"

    monkeypatch.setenv("OUROBOROS_SUBAGENTS", stored)  # the applied settings plane the pool reads
    monkeypatch.setattr(rsc, "reviewer_slot_last_executions", lambda: {})
    monkeypatch.setattr(server_maintenance, "review_pool_migration_records", lambda: {})
    monkeypatch.setattr(settings_mod, "_review_pool_costs", lambda items: {})
    body = json.loads(asyncio.run(settings_mod.api_review_pool(None)).body)
    assert [(row["subagent_id"], row["delivery"]) for row in body["pool"]] == [
        ("bare", "native"), ("packed", "packet"), ("session", "session")]
    # The same fact on the rows every review surface runs.
    assert [(slot.slot_id, slot.retrieves) for slot in rsc.review_pool_slots()] == [
        ("bare", True), ("packed", False), ("session", True)]


# --- #1116: an OpenAI-compatible-only install ------------------------------------------


def test_a_compatible_only_install_reviews_on_main(clean_env):
    from ouroboros.deep_self_review import deep_review_route
    from ouroboros.subscription_install_presets import factory_review_rows

    doc = {"OPENAI_COMPATIBLE_BASE_URL": "https://llm.example/v1", "OUROBOROS_MODEL": "openai-compatible::glm-5.3"}
    for key, value in doc.items():
        clean_env.setenv(key, value)
    # The factory POOL is ONE seat on the one reachable model (owner Q5=A: copies of
    # Main would multiply the cost without a second opinion; quorum 1 of 1); a
    # configured catalog can select a different explicit panel.
    assert [row["route"]["target_id"] for row in factory_review_rows(doc)] == ["openai-compatible::glm-5.3"]
    # The deep self-review runs on Main too (decision 3A), on that route.
    clean_env.setenv("OPENAI_COMPATIBLE_API_KEY", "test-only-key")
    assert deep_review_route() == ("", "openai-compatible::glm-5.3")
    from ouroboros.reviewer_slot_config import review_pool_slots
    from tests.review_pool_rosters import set_review_pool

    models = ["openai-compatible::a", "openai-compatible::b"]
    set_review_pool(clean_env, models)
    assert [slot.model for slot in review_pool_slots()] == models


@pytest.mark.parametrize("other_key", ["OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_BASE_URL"])
def test_another_remote_route_keeps_the_existing_defaults(clean_env, other_key):
    """Whatever other access sits beside it — a router key, another direct key, the legacy
    base — the factory follows the chosen compatible Main (owner 4A)."""
    from ouroboros.subscription_install_presets import factory_review_rows

    doc = {"OPENAI_COMPATIBLE_BASE_URL": "https://llm.example/v1", "OUROBOROS_MODEL": "openai-compatible::glm-5.3",
           other_key: "x-key" if other_key != "OPENAI_BASE_URL" else "https://base.example"}
    assert [row["route"]["target_id"] for row in factory_review_rows(doc)] == ["openai-compatible::glm-5.3"]


# --- one-time notices (#1334, #1335) --------------------------------------------------


@pytest.mark.parametrize(("document", "settings", "expected"), [
    (None, {"OUROBOROS_MAX_ROUNDS": "unlimited", "OUROBOROS_TASK_ABS_CEILING_SEC": "unlimited"}, []),  # fresh
    ({"OUROBOROS_MAX_ROUNDS": "unlimited", "OUROBOROS_TASK_ABS_CEILING_SEC": "unlimited"}, {}, []),
    ({"OUROBOROS_MAX_ROUNDS": "abc", "OUROBOROS_TASK_ABS_CEILING_SEC": "unlimited"}, {"OUROBOROS_MAX_ROUNDS": 200},
     [("OUROBOROS_MAX_ROUNDS", 200, "saved_invalid")]),
    (None, {"OUROBOROS_MAX_ROUNDS": 120, "OUROBOROS_TASK_ABS_CEILING_SEC": "unlimited"},
     [("OUROBOROS_MAX_ROUNDS", 120, "env")]),
])
def test_finite_bound_facts_name_only_what_the_document_and_env_show(document, settings, expected):
    from ouroboros.upgrade_notices import optional_bound_facts, optional_bounds_notice

    facts = optional_bound_facts(document, settings)
    assert [(f["key"], f["value"], f["origin"]) for f in facts] == expected
    text = optional_bounds_notice(facts)
    assert bool(text) == bool(expected)
    if expected:
        assert "nothing was changed here" in text and "chose" not in text


def test_the_classifier_ignores_the_process_environment_startup_projects_settings_into(monkeypatch):
    from ouroboros.upgrade_notices import optional_bound_facts

    # apply_settings_to_env has already exported the document default before the notice runs.
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "200")
    facts = optional_bound_facts({}, {"OUROBOROS_MAX_ROUNDS": 200, "OUROBOROS_TASK_ABS_CEILING_SEC": "unlimited"})
    assert [(f["value"], f["origin"]) for f in facts] == [(200, "document_absent_key")]


@pytest.mark.parametrize(("document", "launch_env", "expected", "origin", "raw"), [
    ({"OUROBOROS_MAX_ROUNDS": None}, "77", 200, "saved_invalid", None),
    ({"OUROBOROS_MAX_ROUNDS": 42}, "77", 42, "saved", 42),
    (None, "77", 77, "env", 77),
    ({"OUROBOROS_MAX_ROUNDS": "unlimited"}, "77", None, None, None),
])
def test_startup_notice_matches_loaded_runtime_bounds_and_raw_presence(
        monkeypatch, tmp_path, document, launch_env, expected, origin, raw):
    from ouroboros import config as cfg, upgrade_notices as notices
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot
    from supervisor import message_bus as bus, state as ss

    lifetime = "OUROBOROS_TASK_ABS_CEILING_SEC"
    rounds = "OUROBOROS_MAX_ROUNDS"
    key = lifetime if (document and lifetime in document) or launch_env == "60" else rounds
    other = rounds if key == lifetime else lifetime
    path = tmp_path / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", path)
    for setting in cfg.SETTINGS_DEFAULTS:
        monkeypatch.delenv(setting, raising=False)
    if launch_env is not None:
        monkeypatch.setenv(key, launch_env)
    monkeypatch.setenv(other, "unlimited")
    if document is not None:  # an install that already carries the consciousness level (no one-time copy)
        path.write_text(json.dumps({other: "unlimited", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full", **document}),
                        encoding="utf-8")
    before = path.read_bytes() if path.exists() else None
    for name, value in {"DRIVE_ROOT": tmp_path, "STATE_PATH": tmp_path / "state/state.json",
                        "STATE_LAST_GOOD_PATH": tmp_path / "state/state.last_good.json",
                        "STATE_LOCK_PATH": tmp_path / "locks/state.lock"}.items():
        monkeypatch.setattr(ss, name, value)
    monkeypatch.setattr(bus, "DATA_DIR", tmp_path)
    from ouroboros.startup_migrations import prepare_startup_state
    prepare_startup_state(tmp_path)
    monkeypatch.setattr(bus, "get_bridge", lambda: None)
    ss.save_state({"owner_chat_id": 7, "owner_id": 1})

    settings = cfg.load_settings()
    projected = {}
    cfg.apply_settings_to_env(settings, environ=projected)
    with task_settings_scope(task_settings_snapshot(settings, projected)):
        effective = cfg.get_task_abs_ceiling_sec() if key == lifetime else cfg.get_max_rounds()
        assert effective == expected
        notices.startup_upgrade_notices(settings)
        notices.startup_upgrade_notices(settings)
    assert (path.read_bytes() if path.exists() else None) == before
    facts = notices.optional_bound_facts(notices._raw_settings_document(), settings)
    rows = [r for r in dialogue_test.log_rows(tmp_path / "logs/chat.jsonl")
            if r.get("type") == "optional_bounds_notice"]
    if expected is None:
        assert facts == [] and rows == []
        return
    assert facts == [{"key": key, "value": effective, "origin": origin, "raw": raw}]
    assert len(rows) == 1 and rows[0]["direction"] == "system"
    text = rows[0]["text"]
    assert f"= {effective} {'seconds' if key == lifetime else 'rounds'}" in text
    assert ("key is absent" in text) == (origin == "document_absent_key")
    assert ("finite fallback" in text) == (origin == "saved_invalid")
    assert "runtime minimum" not in text  # an accepted value applies as written
    assert "nothing was changed here" in text and "chose" not in text


@pytest.fixture
def notice_world(monkeypatch, tmp_path):
    import supervisor.message_bus as bus
    import supervisor.state as sstate
    from ouroboros import upgrade_notices

    monkeypatch.setattr(bus, "DATA_DIR", tmp_path)
    from ouroboros.startup_migrations import prepare_startup_state
    prepare_startup_state(tmp_path)
    state = {"owner_chat_id": 7}
    sent = []

    def update(fn):
        fn(state)

    monkeypatch.setattr(sstate, "load_state", lambda: dict(state))
    monkeypatch.setattr(sstate, "update_state", update)
    monkeypatch.setattr(bus, "send_with_budget", lambda chat, text, **kw: sent.append((chat, text, kw)))
    monkeypatch.setattr(upgrade_notices, "_raw_settings_document", lambda: {})
    monkeypatch.delenv("OUROBOROS_MAX_ROUNDS", raising=False)
    monkeypatch.delenv("OUROBOROS_TASK_ABS_CEILING_SEC", raising=False)
    monkeypatch.delenv("OUROBOROS_REVIEW_ENFORCEMENT", raising=False)
    return SimpleNamespace(state=state, sent=sent, notices=upgrade_notices)


LIGHT_BOX = ("⚙️ An empty Light model now follows its “Use the local model for this role” box everywhere. Here the box is ticked and "
             "Main is a cloud model, so {moved} now run on the local model too, instead of openai/main.{safety}{absent} "
             "Untick the box under Light in Settings › Models to keep them on Main.")
_SAFETY_HOLD = " A Safety check the local model does not answer holds the action."
_SAFETY_WALK = " A Safety check the local model does not answer goes to your Fallback models and holds the action if none answers."
_LIGHT_MOVED = "memory consolidation, Light subagents, review verdict reading and duplicate checks"
_ALL_MOVED = f"Safety checks, {_LIGHT_MOVED}"


@pytest.mark.parametrize("changes, said", [
    # The install the 15.11 rule moves: a cloud Main, an empty Light, its box ticked, a local model configured.
    ({}, LIGHT_BOX.format(moved=_ALL_MOVED, safety=_SAFETY_HOLD, absent="")),
    # The walk over the Fallback models is said only where a chain is set.
    ({"OUROBOROS_MODEL_FALLBACKS": "openai/spare"}, LIGHT_BOX.format(moved=_ALL_MOVED, safety=_SAFETY_WALK, absent="")),
    # A Supervisor with its own model, or asked by no Safety mode, does not move: its sentences are left out.
    ({"OUROBOROS_MODEL_SAFETY": "openai/checker"}, LIGHT_BOX.format(moved=_LIGHT_MOVED, safety="", absent="")),
    ({"OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"},
     LIGHT_BOX.format(moved=_LIGHT_MOVED, safety="", absent="")),
    ({"LOCAL_MODEL_SOURCE": ""}, LIGHT_BOX.format(
        moved=_ALL_MOVED, safety=_SAFETY_HOLD, absent=" No local model is configured: until you add one or untick the "
        "box, every Safety check goes that way and these calls get no answer.")),
    # Nothing moves, nothing is said: the box unticked, a Light model of its own, a local Main (by its box or by
    # the local label its model is stored with).
    ({"USE_LOCAL_LIGHT": False}, ""), ({"OUROBOROS_MODEL_LIGHT": "openai/light"}, ""), ({"USE_LOCAL_MAIN": True}, ""),
    ({"OUROBOROS_MODEL": "qwen3 (local)"}, ""),
])
def test_an_install_whose_light_box_now_decides_hears_once_which_calls_moved(notice_world, changes, said):
    """Owner, 15.11: an empty Light model follows its own local box for every call. An install with that box ticked
    under a cloud Main hears once what moved; every other install is judged once and hears nothing, also when the
    box is ticked later: that is its owner's act under the rule, never news of an update."""
    settings = {"OUROBOROS_MODEL": "openai/main", "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_SAFETY": "",
                "USE_LOCAL_MAIN": False, "USE_LOCAL_LIGHT": True, "LOCAL_MODEL_SOURCE": "org/model",
                "OUROBOROS_SAFETY_MODE": "full", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full", **changes}
    assert notice_world.notices.light_local_notice(settings) == said
    notice_world.state.update(optional_bounds_notified="already", command_timeout_notified="already")
    notice_world.notices.startup_upgrade_notices(settings)
    moved_later = {**settings, "OUROBOROS_MODEL_LIGHT": "", "USE_LOCAL_LIGHT": True, "USE_LOCAL_MAIN": False}
    notice_world.notices.startup_upgrade_notices(moved_later)
    assert [(text, kw["system_type"]) for _chat, text, kw in notice_world.sent] == (
        [(said, "light_local_box_notice")] if said else [])
    assert notice_world.state["light_local_box_notified"]


@pytest.mark.parametrize("seeded", [False, True])
def test_the_light_rule_is_judged_at_the_first_start_even_with_no_owner_to_tell_yet(notice_world, seeded):
    """An upgraded install with no owner chat bound at the first start of this version (its setup never finished,
    seeded with its settings or not; a first state is born with the mark) ran no work under the old rule: it is judged
    at once, so the box it has or gets is never told as news once an owner is bound. The others stay owed till then."""
    moved = {"OUROBOROS_MODEL": "openai/main", "USE_LOCAL_LIGHT": True, "LOCAL_MODEL_SOURCE": "org/model"}
    said = notice_world.notices.light_local_notice(moved)
    owner_chat = notice_world.state.pop("owner_chat_id")
    # A state that does not know its owner chat (a recovery, a read that is not current) is no fresh install: owed.
    notice_world.notices.startup_upgrade_notices(moved)
    assert "light_local_box_notified" not in notice_world.state and not notice_world.sent
    notice_world.state["owner_chat_id"] = None  # known, and nobody bound yet
    notice_world.notices.startup_upgrade_notices(moved if seeded else {})
    assert notice_world.state["light_local_box_notified"] and not notice_world.sent
    assert notice_world.state["subscription_roles_notified"]  # the subscription roles' rule is judged with it
    assert "optional_bounds_notified" not in notice_world.state
    notice_world.state["owner_chat_id"] = owner_chat
    notice_world.notices.startup_upgrade_notices(moved)
    assert said and "light_local_box_notice" not in [kw["system_type"] for _chat, _text, kw in notice_world.sent]


def test_an_older_install_whose_unset_roles_ran_on_a_key_hears_once_where_they_run(notice_world, monkeypatch):
    """Owner: after an update a role set nowhere loses its old automatic assignment too. An older install whose unset
    Light and Fallback models a key served beside a subscription Main hears once where they run now, naming no price;
    a role saved (blank included), ticked local or set by the operator's variable, a Main on a key or run local by its
    box hear nothing (a fresh install is born with it marked: ``BORN_SETTLED_NOTICE_KEYS``)."""
    from ouroboros.config import _parse_model_list
    from ouroboros.server_runtime import provider_slot_proposals

    for key in ("OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"):
        monkeypatch.delenv(key, raising=False)
    document = {"OUROBOROS_MODEL": "claudexor::codex=fixture-main", "OPENROUTER_API_KEY": "fixture-only"}
    settings = {**document, "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": "", "OUROBOROS_MODEL_SAFETY": "",
                "OUROBOROS_SAFETY_MODE": "full", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}
    before = provider_slot_proposals(settings, by_key_only=True)  # what the key alone proposed before the rule
    light, chain = before["OUROBOROS_MODEL_LIGHT"], ", ".join(_parse_model_list(before["OUROBOROS_MODEL_FALLBACKS"]))
    said = ("⚙️ Main runs on a subscription here, so roles you have not set no longer run on an API key by default: "
            f"Light and the Safety checks that follow it now run on Main instead of {light}; the Fallback models {chain} "
            "are no longer tried. To put a role on a key again, choose its model in Settings › Models.")
    notice = notice_world.notices.subscription_roles_notice
    assert light and chain and notice(document, settings) == said
    unchecked = {**settings, "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"}
    assert notice(document, unchecked) == said.replace("Light and the Safety checks that follow it now run", "Light now runs")
    saved = {**document, "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""}
    assert "" == notice(saved, settings) == notice(document, {**settings, "USE_LOCAL_LIGHT": True, "USE_LOCAL_FALLBACK": True})
    assert "" == notice(document, {**settings, "OUROBOROS_MODEL": "fixture/main"}) == notice(
        document, {**settings, "USE_LOCAL_MAIN": True})
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "fixture/operator-light")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fixture/operator-spare")
    assert notice(document, settings) == ""
    for key in ("OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"):
        monkeypatch.delenv(key)
    monkeypatch.setattr(notice_world.notices, "_raw_settings_document", lambda: dict(document))
    notice_world.state.update(optional_bounds_notified="already", command_timeout_notified="already")
    notice_world.notices.startup_upgrade_notices(settings)
    notice_world.notices.startup_upgrade_notices(settings)
    assert [(text, kw["system_type"]) for _chat, text, kw in notice_world.sent] == [(said, "subscription_roles_notice")]
    assert notice_world.state["subscription_roles_notified"]


def test_an_upgraded_untouched_install_hears_each_notice_once(notice_world):
    # Which reviewers run is the review-pool migration's own report
    # (server_maintenance._startup_review_pool_notice), not an upgrade notice.
    notice_world.notices.startup_upgrade_notices({})
    assert [kw["system_type"] for _chat, _text, kw in notice_world.sent] == ["optional_bounds_notice",
                                                                             "command_timeout_notice"]
    assert all(kw["require_write"] and kw["role"] == "system" for _c, _t, kw in notice_world.sent)
    assert "200 rounds" in notice_world.sent[0][1] and "21600 seconds" in notice_world.sent[0][1]
    notice_world.notices.startup_upgrade_notices({})
    assert len(notice_world.sent) == 2  # never repeated
    assert "optional_bounds_notified" in notice_world.state and "command_timeout_notified" in notice_world.state
    assert not hasattr(notice_world.notices, "REVIEWER_DEFAULT_NOTICE")


@pytest.mark.parametrize("saved, shown", [(1800, "(1800 s by default; 1800 s in this install's settings)"),
                                          (900, "(1800 s by default; 900 s in this install's settings)")])
def test_every_install_that_ran_under_the_per_call_ceiling_hears_once_that_it_retired(notice_world, monkeypatch,
                                                                                       saved, shown):
    # The read seam strips the retired key, so the value shown is the document's; a configured value too.
    monkeypatch.setattr(notice_world.notices, "_raw_settings_document",
                        lambda: {"OUROBOROS_PER_CALL_TIMEOUT_CEILING_SEC": saved})
    settings = {"OUROBOROS_TASK_IDLE_TIMEOUT_SEC": 900}
    notice_world.notices.startup_upgrade_notices(settings)
    notice_world.notices.startup_upgrade_notices(settings)
    texts = [text for _chat, text, kw in notice_world.sent if kw["system_type"] == "command_timeout_notice"]
    assert len(texts) == 1 and texts[0].startswith(f"⏱️ The separate per-call ceiling of earlier versions {shown} "
                                                   "is retired. ")
    assert "spent, or a timeout this platform cannot wait on, starts no command" in texts[0]
    assert "await_messages wait lasts as long as it asks, within the deadline and Stop" in texts[0]
    assert "flagged idle after Idle Timeout (900 s here) of silence" in texts[0]


def test_the_retired_per_call_ceiling_has_no_getter_and_a_stored_value_is_stripped(tmp_path, monkeypatch):
    """The last readers moved (commands 3A, await_messages B, silence A): a document that saved the
    1800 default (nearly every install) loads without it, the env cannot bring it back, and the
    retired-key notice names what replaced it."""
    import json

    from ouroboros import config, runtime_limits
    from ouroboros.settings_defaults import RETIRED_SETTING_KEYS, RETIRED_SETTING_SUCCESSORS, retired_setting_keys_notice

    key = "OUROBOROS_PER_CALL_TIMEOUT_CEILING_SEC"
    assert key in RETIRED_SETTING_KEYS and key not in config.SETTINGS_DEFAULTS
    assert not hasattr(config, "get_per_call_timeout_ceiling_sec")
    assert not hasattr(runtime_limits, "get_per_call_timeout_ceiling_sec")
    assert RETIRED_SETTING_SUCCESSORS[key] == ("OUROBOROS_TOOL_TIMEOUT_SEC", "OUROBOROS_TASK_IDLE_TIMEOUT_SEC")
    assert f"{key} -> OUROBOROS_TOOL_TIMEOUT_SEC, OUROBOROS_TASK_IDLE_TIMEOUT_SEC" in retired_setting_keys_notice((key,))
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({key: 1800, "OUROBOROS_MAX_WORKERS": 7}), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    monkeypatch.setenv(key, "30")
    loaded = config.load_settings()
    assert int(loaded["OUROBOROS_MAX_WORKERS"]) == 7 and key not in loaded


def _boot(monkeypatch, root, prior=None):
    """Point the real state writers at ``root``, boot it through ``init_state`` and bind an owner chat.

    ``prior`` is a readable legacy state the boot adopts; without it the boot mints a first state."""
    import supervisor.message_bus as bus
    from ouroboros.launch_roots import BASIS_ENV
    from ouroboros.startup_migrations import prepare_startup_state
    from supervisor import state as ss

    for name, path in {"DRIVE_ROOT": root, "STATE_PATH": root / "state/state.json",
                       "STATE_LAST_GOOD_PATH": root / "state/state.last_good.json",
                       "STATE_LOCK_PATH": root / "locks/state.lock"}.items():
        monkeypatch.setattr(ss, name, path)
    monkeypatch.setattr(ss, "check_openrouter_ground_truth", lambda: None)
    monkeypatch.delenv(BASIS_ENV, raising=False)  # init_state pins the basis into the environment
    monkeypatch.setattr(bus, "DATA_DIR", root)
    prepare_startup_state(root)
    if prior is not None:
        raw = json.dumps(prior).encode("utf-8")
        ss.STATE_PATH.write_bytes(raw)
        ss.STATE_LAST_GOOD_PATH.write_bytes(raw)
    assert ss.init_state().quality == "current"
    ss.update_state(lambda st: st.update(owner_id=1, owner_chat_id=7))
    return ss


def test_a_created_first_state_owes_no_ceiling_notice_and_an_adopted_one_hears_it_once(monkeypatch, tmp_path):
    """A fresh install never ran under the per-call ceiling: its first state is born with the notice settled, so a
    settings document and a bound owner owe it nothing (owner decision 2026-11-20). An upgraded install that ran
    under the implicit 1800 s default need not have saved the key (Opus R1): an adopted state without the marker
    still hears it once, in words that claim no ceiling of this install, only what earlier versions did."""
    import supervisor.message_bus as bus
    from ouroboros import upgrade_notices as notices

    sent = []
    monkeypatch.setattr(bus, "send_with_budget", lambda chat, text, **kw: sent.append((kw["system_type"], text)))
    monkeypatch.setattr(notices, "_raw_settings_document", lambda: {"OUROBOROS_MAX_WORKERS": 5})
    unbounded = {"OUROBOROS_MAX_ROUNDS": "unlimited", "OUROBOROS_TASK_ABS_CEILING_SEC": "unlimited"}
    _boot(monkeypatch, tmp_path / "fresh")
    notices.startup_upgrade_notices(unbounded)
    assert [kind for kind, _text in sent] == []
    ss = _boot(monkeypatch, tmp_path / "upgraded", prior={
        "created_at": "2026-07-30T00:00:00+00:00", "session_id": "old-session", "owner_id": 1, "owner_chat_id": 7,
        "owner_external_id": None, "owner_external_chat_id": None, "evolution_mode_enabled": False,
        "evolution_owner_stopped": False, "bg_consciousness_enabled": False})
    assert notices.COMMAND_TIMEOUT_NOTICE_KEY not in ss.load_state()
    notices.startup_upgrade_notices(unbounded)
    notices.startup_upgrade_notices(unbounded)
    [text] = [text for kind, text in sent if kind == "command_timeout_notice"]
    assert text.startswith("⏱️ The separate per-call ceiling of earlier versions (1800 s by default) is retired. ")
    assert "this install" not in text and "on this install" not in text
    assert ss.load_state()[notices.COMMAND_TIMEOUT_NOTICE_KEY]


def test_a_minted_state_is_still_told_once_what_its_facts_show(monkeypatch, tmp_path):
    """Only news of an earlier release is born settled: a task bound set by the environment of a brand-new install
    is a fact about this install, judged when an owner is there to tell, once."""
    import supervisor.message_bus as bus
    from ouroboros import upgrade_notices as notices

    sent = []
    monkeypatch.setattr(bus, "send_with_budget", lambda chat, text, **kw: sent.append((kw["system_type"], text)))
    monkeypatch.setattr(notices, "_raw_settings_document", lambda: None)
    ss = _boot(monkeypatch, tmp_path)
    minted = ss.load_state()
    assert all(minted[key] for key in notices.BORN_SETTLED_NOTICE_KEYS)
    assert not any(key in minted for key in notices.JUDGED_BY_FACTS_NOTICE_KEYS)
    settings = {"OUROBOROS_MAX_ROUNDS": 150, "OUROBOROS_TASK_ABS_CEILING_SEC": "unlimited"}
    notices.startup_upgrade_notices(settings)
    notices.startup_upgrade_notices(settings)
    assert [kind for kind, _text in sent] == ["optional_bounds_notice"]
    assert "Max Rounds per Task = 150 rounds (set by an environment variable)" in sent[0][1]


def test_every_notice_key_is_born_settled_or_judged_by_facts():
    """A new notice must choose: news of an earlier release (stamped on a first state) or a fact of this install."""
    from ouroboros import upgrade_notices as notices

    keys = {getattr(notices, name) for name in dir(notices) if name.endswith("_NOTICE_KEY")}
    born, judged = notices.BORN_SETTLED_NOTICE_KEYS, notices.JUDGED_BY_FACTS_NOTICE_KEYS
    assert len(born) + len(judged) == len(set(born) | set(judged)) == len(keys)
    assert set(born) | set(judged) == keys and not set(born) & set(judged)


def test_an_install_that_never_ran_under_the_command_ceiling_hears_nothing(notice_world, monkeypatch):
    monkeypatch.setattr(notice_world.notices, "_raw_settings_document", lambda: None)
    notice_world.state["fileless_coverage_notified"] = "already"  # owed to a file-less install, judged on its own below
    notice_world.notices.startup_upgrade_notices({})
    assert [kw["system_type"] for _chat, _text, kw in notice_world.sent] == []
    assert "command_timeout_notified" not in notice_world.state


FILELESS_MOVED = (
    "🛡️ Since this update an install without a settings file runs the work you give it on Outgoing: the Safety "
    "Supervisor reads outgoing actions first, but no longer the selected commands and edits it read on + Commands. "
    "This install has no settings file, so the work you give it now runs that way. To go back, choose + Commands for "
    "“Work you gave it” in Settings › Permissions and checks.")


@pytest.mark.parametrize("document, variable, floor, owed", [
    (None, None, None, True),
    (None, "", "light", True),  # an empty variable sets nothing, and a Light floor holds no other level
    ({}, None, None, False),  # a settings document, even an empty one, keeps Full
    (None, "full", None, False), (None, "off", None, False), (None, "light", None, False),  # the operator's level
    (None, None, "full", False),  # the deployment's floor decides
], ids=["no-file", "empty-variable-light-floor", "document", "variable-full", "variable-off", "variable-light",
        "full-floor"])
def test_an_older_install_without_a_settings_file_hears_once_that_its_work_runs_outgoing(
        notice_world, monkeypatch, tmp_path, document, variable, floor, owed):
    """Owner, 8 Dec 2026 (F2, A): an install without a settings file moves to Outgoing like a new one, and its owner
    hears that once, at the first start that finds an owner chat. Only where nothing else holds the level: no settings
    document, no ``OUROBOROS_SAFETY_MODE``, no deployment floor that refuses Light."""
    import os

    from ouroboros import deployment_policy

    monkeypatch.setattr(notice_world.notices, "_raw_settings_document", lambda: document)
    for key in ("OUROBOROS_SAFETY_MODE", deployment_policy.POLICY_ENV, deployment_policy.GENERATION_ENV):
        monkeypatch.delenv(key, raising=False)
    if variable is not None:
        monkeypatch.setenv("OUROBOROS_SAFETY_MODE", variable)
    if floor is not None:
        policy = tmp_path / "admin" / "deployment-policy.json"
        policy.parent.mkdir()
        policy.write_text(json.dumps({"version": 1, "safety": {"min_coverage": floor}}), encoding="utf-8")
        monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
    deployment_policy.reset_for_tests()
    notice_world.state.update(optional_bounds_notified="already", command_timeout_notified="already")
    try:
        assert notice_world.notices.fileless_coverage_notice(document, os.environ) == (FILELESS_MOVED if owed else "")
        notice_world.notices.startup_upgrade_notices({})
        notice_world.notices.startup_upgrade_notices({})
    finally:
        deployment_policy.reset_for_tests()
    assert [(text, kw["system_type"]) for _chat, text, kw in notice_world.sent] == (
        [(FILELESS_MOVED, "fileless_coverage_notice")] if owed else [])
    assert ("fileless_coverage_notified" in notice_world.state) is owed


def test_no_owner_chat_or_a_failed_write_leaves_the_notice_owed(notice_world, monkeypatch):
    import supervisor.message_bus as bus

    notice_world.state["owner_chat_id"] = 0
    notice_world.notices.startup_upgrade_notices({})
    assert notice_world.sent == [] and "optional_bounds_notified" not in notice_world.state
    notice_world.state["owner_chat_id"] = 7
    monkeypatch.setattr(bus, "send_with_budget", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    notice_world.notices.startup_upgrade_notices({})
    assert "optional_bounds_notified" not in notice_world.state


@pytest.mark.parametrize("quality", ["unavailable", "recovered", "recovered_transient"])
def test_notice_never_uses_unconfirmed_display_owner(notice_world, quality):
    notice_world.state["_state_read"] = {"quality": quality, "source": "backup",
                                         "unconfirmed": ["owner_chat_id"]}
    notice_world.notices.startup_upgrade_notices({})
    assert not notice_world.sent
    assert "optional_bounds_notified" not in notice_world.state


def test_notice_bookkeeping_preserves_recovered_control_uncertainty(monkeypatch, tmp_path):
    from ouroboros import upgrade_notices as notices
    from supervisor import message_bus as bus, state as ss

    for name, path in {"DRIVE_ROOT": tmp_path, "STATE_PATH": tmp_path / "state/state.json",
                       "STATE_LAST_GOOD_PATH": tmp_path / "state/state.last_good.json",
                       "STATE_LOCK_PATH": tmp_path / "locks/state.lock"}.items():
        monkeypatch.setattr(ss, name, path)
    monkeypatch.setattr(bus, "DATA_DIR", tmp_path)
    from ouroboros.startup_migrations import prepare_startup_state
    prepare_startup_state(tmp_path)
    monkeypatch.setattr(bus, "get_bridge", lambda: SimpleNamespace(send_message=lambda *a, **kw: None))
    monkeypatch.setattr(notices, "_raw_settings_document", lambda: {})
    ss.save_state({"owner_chat_id": 7, "owner_id": 1, "bg_consciousness_enabled": True})
    ss.STATE_PATH.write_bytes(b'{broken')
    before = ss.load_state()
    assert ss.control_value(before, "owner_chat_id") == (True, 7)
    assert ss.control_value(before, "bg_consciousness_enabled") == (False, None)
    notices.startup_upgrade_notices({})
    after = ss.load_state()
    assert after[notices.OPTIONAL_BOUNDS_NOTICE_KEY]
    assert ss.control_value(after, "bg_consciousness_enabled") == (False, None)
    assert ss.control_value(after, "owner_chat_id") == (True, 7)


@pytest.mark.parametrize("failure", ["chat_append", "state_marker", "bridge"])
def test_notice_recovers_through_real_chat_and_state_writers(monkeypatch, tmp_path, failure):
    from ouroboros import upgrade_notices as notices
    from ouroboros import dialogue_store as ds
    from supervisor import message_bus as bus, state as ss

    for name, path in {"DRIVE_ROOT": tmp_path, "STATE_PATH": tmp_path / "state/state.json",
                       "STATE_LAST_GOOD_PATH": tmp_path / "state/state.last_good.json",
                       "STATE_LOCK_PATH": tmp_path / "locks/state.lock"}.items():
        monkeypatch.setattr(ss, name, path)
    monkeypatch.setattr(bus, "DATA_DIR", tmp_path)
    from ouroboros.startup_migrations import prepare_startup_state
    prepare_startup_state(tmp_path)
    monkeypatch.setattr(notices, "_raw_settings_document", lambda: {"OUROBOROS_MAX_ROUNDS": 150,
                        "OUROBOROS_TASK_ABS_CEILING_SEC": "unlimited"})
    # Only the task-limits notice is owed here; the command-timeout notice already went.
    ss.save_state({"owner_chat_id": 7, "owner_id": 1, notices.COMMAND_TIMEOUT_NOTICE_KEY: "already"})
    real_update, real_append = ss.update_state, ds.append
    delivered = []
    failed = False

    def fail_once(error=OSError):
        nonlocal failed
        if not failed:
            failed = True
            raise error("injected persistence/delivery failure")

    def update(fn):
        if failure == "state_marker":
            fail_once()
        return real_update(fn)

    def append(*a, **kw):
        if failure == "chat_append":
            fail_once(ds.StoreError)
        return real_append(*a, **kw)

    def send(*a, **kw):
        if failure == "bridge":
            fail_once()
        delivered.append(a)

    monkeypatch.setattr(ss, "update_state", update)
    monkeypatch.setattr(ds, "append", append)
    monkeypatch.setattr(bus, "get_bridge", lambda: SimpleNamespace(send_message=send))
    settings = {}
    notices.startup_upgrade_notices(settings)
    assert not ss.load_state().get(notices.OPTIONAL_BOUNDS_NOTICE_KEY)
    notices.startup_upgrade_notices(settings)
    notices.startup_upgrade_notices(settings)
    assert ss.load_state()[notices.OPTIONAL_BOUNDS_NOTICE_KEY]
    rows = [r for r in dialogue_test.log_rows(tmp_path / "logs/chat.jsonl") if r.get("type") == "optional_bounds_notice"]
    assert len(rows) == 1 and "150 rounds" in rows[0]["text"]
    # Durable web history is the owner delivery witness. External bridge loss
    # does not erase that row or require another visible notice on restart.
    assert len(delivered) == (0 if failure == "bridge" else 1)


BLOCKING_GONE = (
    "⚙️ This install had reviews set to Blocking. That setting is gone with this update: a reviewer's serious "
    "finding, or a review that gave no answer, no longer stops Ouroboros. Outside Cyber Pro it still asks for a "
    "review before changing its own code and reads the answer first; when it disagrees, it goes ahead and says "
    "why. Each time it goes ahead over a serious finding or without an answer, the work card, the restart "
    "message and the Update window name it.")


@pytest.mark.parametrize("where, value, environment, owed", [
    ("document", "blocking", None, True), ("document", " Blocking ", None, True), ("absent", None, "blocking", True),
    ("document", "", "blocking", True), ("document", "advisory", None, False), ("absent", None, "advisory", False),
    ("document", "advisory", "blocking", False), ("document", "strictest", None, False), ("absent", None, None, False),
    ("no_document", None, None, False), ("no_document", None, "blocking", True),
])
def test_an_install_that_had_blocking_hears_once_that_it_is_gone(notice_world, monkeypatch, where, value, environment,
                                                                 owed):
    """STEP4 7(iv) item 4: an install that ran with ``blocking`` hears one sentence once, marked, never again at the
    next boot: its settings document said so, or it saved nothing there and its process environment did. A saved
    choice outranked the environment, so an install that saved another value, or had none, hears nothing."""
    document = None if where == "no_document" else {"OUROBOROS_REVIEW_ENFORCEMENT": value} if where == "document" else {}
    monkeypatch.setattr(notice_world.notices, "_raw_settings_document", lambda: document)
    if environment is not None:
        monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", environment)
    notice_world.notices.startup_upgrade_notices({})
    notice_world.notices.startup_upgrade_notices({})
    texts = [text for _chat, text, kw in notice_world.sent if kw["system_type"] == "review_enforcement_notice"]
    assert texts == ([BLOCKING_GONE] if owed else [])
    assert ("review_enforcement_notified" in notice_world.state) is owed
    assert notice_world.notices.review_enforcement_notice({"OUROBOROS_REVIEW_ENFORCEMENT": "blocking"}, {}) == BLOCKING_GONE


@pytest.mark.parametrize("document, view, owed", [
    ({"OUROBOROS_MODEL_MAX_CONCURRENCY": 3}, {}, True),
    ({"OUROBOROS_MODEL_MAX_CONCURRENCY": 3, "_model_cap_format": 1}, {}, False),  # a 3 saved as the owner's number
    ({"OUROBOROS_MODEL_MAX_CONCURRENCY": 5}, {}, False),
    ({"OUROBOROS_MODEL_MAX_CONCURRENCY": ""}, {}, False),  # a blank shows no 3, whoever wrote it
    ({"OUROBOROS_MODEL_MAX_CONCURRENCY": 3}, {"OUROBOROS_MODEL_MAX_CONCURRENCY": 4}, False),  # the start reads a number
    (None, {}, False),
])
def test_an_install_whose_saved_3_reads_as_not_set_hears_it_once(notice_world, monkeypatch, document, view, owed):
    """Owner 13.11, 6A: the 3 every earlier release saved in "Requests at once per model" reads as not set, and the
    install hears one sentence about it once, while its document still shows that 3 to the read seam."""
    monkeypatch.setattr(notice_world.notices, "_raw_settings_document", lambda: document)
    notice_world.notices.startup_upgrade_notices(view)
    notice_world.notices.startup_upgrade_notices(view)
    texts = [text for _chat, text, kw in notice_world.sent if kw["system_type"] == "model_cap_notice"]
    assert len(texts) == (1 if owed else 0) and ("model_cap_notified" in notice_world.state) is owed
    assert not owed or ("reads as not set" in texts[0] and "If 3 was your choice" in texts[0])
    # Not set is one request at a time on every local engine, the person's own stated server too (review r6, М3).
    assert not owed or ("the built-in local model and your own server, once it has said it is a local engine and the "
                        "app reaches it directly, take one request at a time") in texts[0]


@pytest.mark.parametrize("key, shipped, marker, name, place", [
    ("OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", 6, "_subagent_cap_format", "subagent_cap", "At once, for one task."),
    ("OUROBOROS_BG_WAKEUP_MAX", 14400, "_wake_max_format", "wake_max", "Dashboard › Consciousness › Wakes every."),
])
@pytest.mark.parametrize("saved, marked, viewed, owed", [
    (int, False, "", True), (str, False, None, True),
    (int, True, None, False),  # the owner's own: a number typed since the format marker
    (64, False, None, False),  # any other saved number stays and is not news
    ("", False, None, False), (int, False, 4, False),
    (None, False, None, False),  # a document that never saved the key
    ("fresh", False, None, False),
])
def test_an_install_whose_saved_shipped_number_reads_as_none_hears_it_once(
        notice_world, monkeypatch, key, shipped, marker, name, place, saved, marked, viewed, owed):
    """Owner 21.11 and 22.12.2026: the 6 of "At once, for one task" and the four hours of the longest wait, which every
    earlier release saved by itself, read as no number on existing installs too, and the install hears one sentence
    about it once, in the same place as the model-limit notice."""
    value = saved(shipped) if saved in (int, str) else saved
    document = None if saved == "fresh" else {} if saved is None else {key: value, **({marker: 1} if marked else {})}
    monkeypatch.setattr(notice_world.notices, "_raw_settings_document", lambda: document)
    for _start in range(2):
        notice_world.notices.startup_upgrade_notices({} if viewed is None else {key: viewed})
    texts = [text for _chat, text, kw in notice_world.sent if kw["system_type"] == f"{name}_notice"]
    assert len(texts) == (1 if owed else 0) and (f"{name}_notified" in notice_world.state) is owed
    assert not owed or ("is lifted" in texts[0] and place in texts[0])
