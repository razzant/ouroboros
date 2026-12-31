"""A stored 0 survives the Settings form round trip.

The load path applied ``fallback && !s[key] ? fallback : s[key]`` to every
INPUT_FIELDS row, so a saved ``0`` (``OUROBOROS_CONSCIOUSNESS_DAILY_USD``, the
documented "may not spend" value) rendered as its fallback ``20`` and the next
save of any tab wrote ``20`` back. Only a missing value may take the fallback.

Source pin (the pattern of the other *_static tests) plus the typed server read
the helper relies on. The helper itself runs in the node lane
(``web/tests/settings_stored_zero.test.js``) for the INPUT_FIELDS rows that keep it; the
allowance's own editor is Costs now, and its 0 save/reload and an unrelated Settings save
run against a real server in ``tests/test_costs_allowance_browser.py``.
"""

from __future__ import annotations

import json

import pytest


def test_server_read_keeps_a_saved_zero_and_defaults_only_a_blank():
    # GET /api/settings serves this coercion: the form gets the number 0, never ''
    # or null, so the helper's absence branch cannot swallow it; a blank reads as the default.
    from ouroboros import config as cfg

    key = "OUROBOROS_CONSCIOUSNESS_DAILY_USD"
    assert cfg._coerce_setting_value(key, "0") == 0.0
    assert cfg._coerce_setting_value(key, 0) == 0.0
    assert cfg._coerce_setting_value(key, "") == cfg.SETTINGS_DEFAULTS[key]


def test_coerce_setting_value_rejects_non_finite_floats():
    """Non-finite float literals/values fall back to the default (JSON-safe)."""
    import json
    import math
    from ouroboros import config as cfg

    sentinel = object()
    for key in ("TOTAL_BUDGET", "OUROBOROS_PER_TASK_COST_USD"):
        for raw in ("inf", "-inf", "nan", "1e999", float("inf"), float("-inf"), float("nan")):
            coerced = cfg._coerce_setting_value(key, raw)
            assert math.isfinite(coerced)
            assert coerced == cfg.SETTINGS_DEFAULTS[key]
            json.dumps({key: coerced}, allow_nan=False)
            assert cfg._coerce_setting_value(key, raw, fallback=sentinel) is sentinel


COMMA_LISTS = ("OUROBOROS_STANDING_TOOLS", "OUROBOROS_MODEL_FALLBACKS")


def test_a_stored_no_stays_one_where_a_blank_is_not_and_never_becomes_a_name():
    """``ouroboros settings set KEY false``, the Evolution tab and a seeded file store native values under text keys. A
    switch keeps its refusal; a key, an address, a model or a password stays nothing, for ``false`` is nobody's name. An
    empty map of the agents' computers or of the owner's prices says "none", also against what the launch says."""
    from ouroboros import config as cfg
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS  # role maps parse their own

    read = cfg._coerce_setting_value
    text_keys = [key for key in cfg.SETTINGS_DEFAULTS if key not in MODEL_ROLE_OPTION_KEYS
                 and read(key, " as written ") == " as written "]
    assert {"OUROBOROS_NETWORK_PASSWORD", "OUROBOROS_EXTRA_CA_BUNDLE", "OPENAI_API_KEY", *COMMA_LISTS} <= set(text_keys)
    switches = {key for key in text_keys if cfg.SETTINGS_DEFAULTS[key] in ("true", "false")}
    speak = {"OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "GIGACHAT_PROFANITY_CHECK", "OUROBOROS_MAIN_WEB_SEARCH",
             "OUROBOROS_STARTER_SKILLS", "OUROBOROS_SKILL_SOURCES", *switches}
    assert "OUROBOROS_POST_TASK_EVOLUTION" in switches
    for key in text_keys:
        assert read(key, None) == read(key, "") == "", key
        assert [read(key, text) for text in ("false", "0", "[]")] == ["false", "0", "[]"], key
        for no in (False, 0, [], {}):
            kept = key in speak or no == {} and key in ("OUROBOROS_SUBAGENT_COMPUTERS", "OUROBOROS_MANUAL_PRICING")
            assert read(key, no) == (json.dumps(no) if kept else ""), (key, no)
        assert read(key, {"a": [1]}) == '{"a":[1]}' and read(key, True) == "true", key
        assert read(key, ["a", "b"]) == ("a, b" if key in COMMA_LISTS else '["a","b"]'), key


@pytest.mark.parametrize("no", [False, 0, "false", "No", "0", "off"])
def test_a_saved_no_is_off_for_helpers_and_for_the_review_of_results(monkeypatch, tmp_path, no):
    """``ouroboros settings set OUROBOROS_SUBAGENTS_MODE false`` was taken and read as Auto, without a word."""
    from ouroboros import config as cfg

    keys = ["OUROBOROS_SUBAGENTS_MODE", "OUROBOROS_TASK_REVIEW_MODE"]
    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(cfg, "_BOOT_RUNTIME_MODE", "advanced")
    cfg.SETTINGS_PATH.write_text(json.dumps(dict.fromkeys(keys, no)), encoding="utf-8")
    saved, environ = cfg.load_settings(), {}
    cfg.apply_settings_to_env(saved, environ=environ, keys=keys)
    assert [saved[key] for key in keys] == [environ[key] for key in keys] == ["off", "off"]
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", str(no))  # said by the launch environment
    assert cfg.get_task_review_mode() == "off"
    for key in keys:
        read = cfg._coerce_setting_value
        assert read(key, no, fallback="a typo") == "off" and read(key, "sometimes", fallback="a typo") == "a typo"
        assert read(key, "sometimes") == read(key, "true") == "auto"
        # The switch for helpers hides the launch when blank; the review mode leaves the word to it, as before.
        assert read(key, None) == read(key, "") == ("auto" if key == "OUROBOROS_SUBAGENTS_MODE" else "")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "required")
    for saved_text, reads in (("", "required"), (no, "off")):
        cfg.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_TASK_REVIEW_MODE": saved_text}), encoding="utf-8")
        assert cfg.load_settings()["OUROBOROS_TASK_REVIEW_MODE"] == reads
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "")
    assert cfg.get_task_review_mode() == "auto"
    assert cfg.normalize_safety_mode(no) == ("off" if no == "off" else "full")  # a lower guard is asked for by its own word


@pytest.mark.parametrize(("key", "sent", "in_force"), [
    ("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", False, "false"), ("OUROBOROS_NETWORK_PASSWORD", False, None),
    ("OUROBOROS_NETWORK_PASSWORD", 0, None), ("TOTAL_BUDGET", 0.0, "0.0"),
    ("OUROBOROS_MODEL_FALLBACKS", ["a/b", "c/d"], "a/b, c/d"), ("OUROBOROS_MODEL_FALLBACKS", False, ""),
    ("OUROBOROS_OR_PROVIDER", {"only": ["a"]}, '{"only":["a"]}')])
def test_a_save_takes_effect_as_the_next_start_reads_it(key, sent, in_force):
    """The running process got ``str(False)``: a password ``False`` until the restart, and none after it."""
    from ouroboros import config as cfg

    for value in (sent, cfg._coerce_setting_value(key, sent)):
        environ = {}
        cfg.apply_settings_to_env({key: value}, environ=environ, keys=[key])
        assert environ.get(key) == in_force


@pytest.mark.parametrize(("saved", "mutative", "evolution"), [
    (False, False, False), ("false", False, False), (True, True, True), (None, True, True), ("", True, True)])
def test_a_saved_refusal_outlives_the_next_read_of_the_settings(monkeypatch, tmp_path, saved, mutative, evolution):
    """The next task reads the document again: a refusal holds against Auto and against the launch environment, and a
    blank still means Auto and still leaves the key to the environment."""
    from ouroboros import config as cfg

    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(cfg, "_BOOT_RUNTIME_MODE", "advanced")
    monkeypatch.delenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", raising=False)
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")  # what the process was started with
    cfg.SETTINGS_PATH.write_text(json.dumps({
        "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS": saved, "OUROBOROS_POST_TASK_EVOLUTION": saved}), encoding="utf-8")
    cfg.apply_settings_to_env(cfg.load_settings())
    assert (cfg.get_allow_mutative_subagents(), cfg.get_post_task_evolution_enabled()) == (mutative, evolution)
