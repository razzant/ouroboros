"""Main's System row for a settings change says Auto in Main in words, field by field."""
import json

from ouroboros.gateway.owner_settings import project_settings_changes, settings_change_text

KEY = "OUROBOROS_AUTO_ROUTE"
LUNA, TERRA, SOL = "claudexor::codex=gpt-6-luna", "claudexor::codex=gpt-6-terra", "claudexor::codex=gpt-6-sol"
ASTRA_62, ASTRA_63 = "claudexor::codex=gpt-6.2-astra", "claudexor::codex=gpt-6.3-astra"
UNDECLARED = {"surface": "api", "actor": "not declared"}


def _row(old, new, origin=UNDECLARED):
    projected = project_settings_changes({KEY: {"old": json.dumps(old), "new": json.dumps(new)}})
    return settings_change_text(projected, origin)


def test_turning_auto_on_names_every_route_by_its_model():
    text = _row({}, {"enabled": True, "evaluator": LUNA, "simple": TERRA, "routine": SOL, "complex": ASTRA_63})
    assert text == "Auto on: router Luna, simple Terra, routine Sol, complex Astra 6.3. Changed outside the app."
    assert KEY not in text


def test_a_changed_route_is_said_old_to_new_and_a_major_only_version_only_where_one_name_is_two_models():
    on = {"enabled": True, "evaluator": LUNA, "routine": SOL, "complex": ASTRA_62}
    text = _row(on, {**on, "complex": ASTRA_63, "simple": TERRA})
    assert text == "Auto: simple Terra, complex Astra 6.2 → Astra 6.3. Changed outside the app."
    off = _row(on, {**on, "enabled": False})
    assert off == "Auto off. Changed outside the app."
    luna7 = _row(on, {**on, "evaluator": "claudexor::codex=gpt-7-luna"})
    assert luna7 == "Auto: router Luna 6 → Luna 7. Changed outside the app."
    dropped = _row({**on, "simple": TERRA}, on)
    assert dropped == "Auto: simple Terra → none. Changed outside the app."


def test_the_audit_keeps_only_the_routes_and_an_unreadable_value_stays_withheld():
    projected = project_settings_changes({KEY: {"old": "{}", "new": {"enabled": True, "complex": ASTRA_63, "extra": {"k": "v"}}}})
    assert projected == {KEY: {"old": {"enabled": False}, "new": {"enabled": True, "complex": ASTRA_63}}}
    broken = project_settings_changes({KEY: {"old": "{}", "new": "not json"}})
    assert broken == {KEY: {"withheld": "structure"}}
    assert settings_change_text(broken, UNDECLARED) == f"{KEY} changed. Changed outside the app."
