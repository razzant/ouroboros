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


def test_a_text_setting_stored_as_json_reads_as_that_json_and_only_nothing_reads_as_nothing():
    """``ouroboros settings set KEY false``, the Evolution tab and a seeded file store native values under text keys.
    Each reads as its own JSON text, so its reader meets a refusal, a zero or an empty list; a text reads as written."""
    from ouroboros import config as cfg
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS  # role maps parse their own

    text_keys = [key for key in cfg.SETTINGS_DEFAULTS if key not in MODEL_ROLE_OPTION_KEYS
                 and cfg._coerce_setting_value(key, " as written ") == " as written "]
    assert {"OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "OUROBOROS_POST_TASK_EVOLUTION", "OUROBOROS_STARTER_SKILLS",
            "OUROBOROS_SKILL_SOURCES", *COMMA_LISTS} <= set(text_keys)
    for key in text_keys:
        read = lambda value: cfg._coerce_setting_value(key, value)  # noqa: E731
        assert read(None) == read("") == "", key
        assert [read(text) for text in ("false", "0", "[]")] == ["false", "0", "[]"], key
        for value in (False, True, 0, 1.5, {}, {"a": [1]}):
            assert read(value) == "" if key in COMMA_LISTS else json.loads(read(value)) == value, (key, value)
        assert (read([]), read(["a", "b"])) == (("", "a, b") if key in COMMA_LISTS else ("[]", '["a","b"]')), key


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
