"""Focused contract tests for the Available-subagents settings foundation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ouroboros.config import migrate_legacy_slot_keys
from ouroboros.configured_subagents import (
    MAX_CONFIGURED_SUBAGENTS,
    LEGACY_SUBAGENT_COMPATIBILITY,
    SOURCE_CONFIGURED,
    SOURCE_INVALID,
    SOURCE_LEGACY_MIGRATED,
    SOURCE_ONBOARDING_DEFAULT,
    SOURCE_UNDECIDED,
    SUBAGENTS_RECEIPT_KEY,
    SUBAGENTS_SETTING,
    configured_subagents_fingerprint,
    normalize_configured_subagents,
    parse_configured_subagents,
    serialize_configured_subagents,
    resolve_configured_subagents,
    resolve_settings_subagent_candidate,
)
from ouroboros.server_runtime import apply_runtime_provider_defaults
from ouroboros.settings_defaults import OPENROUTER_HELPER_DEFAULTS


def _row(row_id: str = "builder", **overrides):
    row = {
        "subagent_id": row_id,
        "name": "Builder",
        "recommended_use": "Use for substantial implementation.",
        "route": {
            "kind": "agent_session",
            "target_id": "codex=gpt-5.6-sol",
            "credential_profile_id": "",
        },
        "effort": "medium",
    }
    row.update(overrides)
    return row


def _config(*rows, enabled=True):
    return {"enabled": enabled, "items": list(rows or (_row(),))}


@pytest.fixture
def _clean_subagent_env(monkeypatch):
    for key in (
        SUBAGENTS_SETTING,
        "OUROBOROS_SUBAGENT_HARNESS",
        "OUROBOROS_SUBAGENT_PROFILE",
    ):
        monkeypatch.delenv(key, raising=False)


def test_strict_config_round_trips_object_and_json_to_one_canonical_string():
    config_from_object, canonical = normalize_configured_subagents(_config())
    config_from_json = parse_configured_subagents(canonical)

    assert config_from_object == config_from_json
    # `name` is retired (1=A): the canonical string is the fixture minus the
    # legacy key — dropping it on serialize IS the migration.
    expected = _config()
    for item in expected["items"]:
        item.pop("name", None)
        if item["route"]["kind"] == "agent_session":
            item["access"] = "full"
    assert json.loads(canonical) == expected
    assert canonical == normalize_configured_subagents(canonical)[1]
    assert configured_subagents_fingerprint(config_from_object) == (configured_subagents_fingerprint(config_from_json))
    assert LEGACY_SUBAGENT_COMPATIBILITY == "remove_after_next_minor_release"


def test_session_access_defaults_full_and_preserves_an_explicit_lower_choice():
    original, original_bytes = normalize_configured_subagents(_config())
    explicit_default, default_bytes = normalize_configured_subagents(_config(_row(access="workspace_write")))
    assert explicit_default != original and default_bytes != original_bytes
    assert explicit_default.items[0].access == "workspace_write"

    configured, serialized = normalize_configured_subagents(_config(
        _row("broad"), _row("ordinary", access="workspace_write"), _row("reader", access="readonly"),
    ))
    assert [row.access for row in configured.items] == ["full", "workspace_write", "readonly"]
    assert json.loads(serialized)["items"][0]["access"] == "full"
    assert json.loads(serialized)["items"][1]["access"] == "workspace_write"
    assert parse_configured_subagents(serialized) == configured
    full_only = parse_configured_subagents(_config(_row(access="full")))
    assert configured_subagents_fingerprint(full_only) == configured_subagents_fingerprint(original)


@pytest.mark.parametrize("access", [None, {}, "FULL"])
def test_invalid_actor_access_is_not_silently_coerced(access):
    with pytest.raises(ValueError, match="access must be readonly, workspace_write or full"):
        parse_configured_subagents(_config(_row(access=access)))


def test_api_actor_cannot_request_session_access():
    row = _row(route={"kind": "api_model", "target_id": "provider/model"})
    config, serialized = normalize_configured_subagents(_config(row))
    assert config.items[0].access == ""
    assert "access" not in json.loads(serialized)["items"][0]
    row["access"] = "full"
    with pytest.raises(ValueError, match="meaningful only for agent_session"):
        parse_configured_subagents(_config(row))


def test_unsaved_candidate_composition_retains_selected_access(_clean_subagent_env):
    candidate = parse_configured_subagents(_config(_row(access="full")))
    resolution = resolve_configured_subagents({}, default_candidate=candidate)
    assert resolution.config == candidate
    assert resolution.config.items[0].access == "full"


def test_access_edit_changes_existing_preset_fingerprint():
    raw = _config()
    receipt = {"source": SOURCE_ONBOARDING_DEFAULT,
               "available_subagents_fingerprint": configured_subagents_fingerprint(parse_configured_subagents(raw)),
               "available_subagents": json.loads(json.dumps(raw))}
    settings = {SUBAGENTS_SETTING: raw, SUBAGENTS_RECEIPT_KEY: receipt}
    assert resolve_configured_subagents(settings).source == SOURCE_ONBOARDING_DEFAULT
    raw["items"][0]["access"] = "workspace_write"
    assert resolve_configured_subagents(settings).source == SOURCE_CONFIGURED


def test_shared_browser_backend_contract_fixture_has_identical_acceptance():
    fixture_path = (
        Path(__file__).resolve().parents[1]
        / "web"
        / "tests"
        / "fixtures"
        / "available_subagents_contract.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    for case in fixture["valid"]:
        parsed = parse_configured_subagents(case["value"])
        assert parsed.items, case["name"]

    for case in fixture["invalid"]:
        with pytest.raises(ValueError, match=".+"):
            parse_configured_subagents(case["value"])


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"enabled": "true", "items": []}, "enabled must be a boolean"),
        (_config(_row("bad id")), "subagent_id must match"),
        (
            _config(_row(route={"kind": "api_model", "target_id": "x", "credential_profile_id": "account"})),
            "meaningful only for agent_session",
        ),
        (_config(_row(route={"kind": "agent_session", "target_id": "codex::model"})), "session target"),
        (_config(_row(route={"kind": "agent_session", "target_id": "codex="})), "session model is empty"),
        (_config(_row(route={"kind": "agent_session", "target_id": "codex=a=b"})), "at most one"),
    ],
)
def test_strict_parser_rejects_ambiguous_or_lossy_shapes(payload, match):
    with pytest.raises(ValueError, match=match):
        parse_configured_subagents(payload)


def _distinct_rows(count):
    """Valid rows on distinct engines with the fields an owner sets: session rows with an account pin and access,
    API reviewers with packet delivery and a factory origin, a processing tier; every third switched off; the
    last with a longest stable id and multilingual guidance."""
    rows = []
    for i in range(count):
        row = (_row(f"row-{i}", route={"kind": "agent_session", "target_id": f"codex=model-{i}",
                                       "credential_profile_id": f"pin-{i % 4}" if i % 4 else ""}, access="workspace_write")
               if i % 2 else
               _row(f"row-{i}", route={"kind": "api_model", "target_id": f"openai/model-{i}"}, review_eligible=True,
                    delivery="packet", minted_from="factory_default", processing_preference="economy"))
        del row["name"]  # retired: parsed, never written back
        rows.append({**row, **({"enabled": False} if i % 3 == 2 else {})})
    if rows:
        rows[-1].update(subagent_id="z" * 64, recommended_use="Последняя строка: 長い説明 — kept whole.",
                        effort="high", review_eligible=True)
    return rows


@pytest.mark.parametrize("list_enabled", [True, False])
@pytest.mark.parametrize("count", [26, 27, 49, 50, 51])
def test_the_ceiling_is_fifty_saved_rows_off_or_on_and_row_precise(count, list_enabled):
    """The one ceiling of the catalog and of a review wave is 50 saved rows (it was 26: the 10 helper
    rows plus the 16 former review-lane seats the pool took in). A switched-off row and a list switched
    off count; one row past it refuses the whole value, never a value cut to 50. At the edge the value
    round-trips whole: ids, order, routes, access, effort, marks and guidance; JS holds the same number."""
    assert MAX_CONFIGURED_SUBAGENTS == 50
    js = (Path(__file__).resolve().parents[1] / "web" / "modules" / "subagents_settings.js").read_text(encoding="utf-8")
    assert f"export const MAX_AVAILABLE_SUBAGENTS = {MAX_CONFIGURED_SUBAGENTS};" in js
    payload = _config(*_distinct_rows(count), enabled=list_enabled)
    if count > MAX_CONFIGURED_SUBAGENTS:
        with pytest.raises(ValueError, match=f"has {count} rows; maximum is {MAX_CONFIGURED_SUBAGENTS}$"):
            parse_configured_subagents(payload)
        return
    parsed = parse_configured_subagents(payload)
    canonical = serialize_configured_subagents(parsed)
    again = parse_configured_subagents(canonical)
    assert again == parsed and json.loads(canonical) == payload and serialize_configured_subagents(again) == canonical
    assert [row.subagent_id for row in again.items] == [row["subagent_id"] for row in payload["items"]]
    assert sum(row.enabled is False for row in again.items) == count // 3 and again.enabled is list_enabled


# --- PR-3 package A: review-pool fields on the catalog row -----------------------

def _api_row(row_id: str = "critic", **overrides):
    return _row(row_id, route={"kind": "api_model", "target_id": "openai/gpt-5.5"}, **overrides)


def test_review_eligible_defaults_false_and_is_written_only_when_true():
    config = parse_configured_subagents(_config(_row(), _api_row(review_eligible=True)))
    assert [row.review_eligible for row in config.items] == [False, True]
    serialized = json.loads(serialize_configured_subagents(config))
    assert "review_eligible" not in serialized["items"][0]
    assert serialized["items"][1]["review_eligible"] is True
    with pytest.raises(ValueError, match="review_eligible must be a boolean"):
        parse_configured_subagents(_config(_api_row(review_eligible="yes")))


def test_delivery_is_an_api_row_field_defaulting_to_native_and_packet_round_trips():
    native = parse_configured_subagents(_config(_api_row(review_eligible=True))).items[0]
    assert native.delivery == "native"
    packet_config = parse_configured_subagents(_config(_api_row(review_eligible=True, delivery="packet")))
    assert packet_config.items[0].delivery == "packet"
    serialized = json.loads(serialize_configured_subagents(packet_config))
    assert serialized["items"][0]["delivery"] == "packet"
    # The native default is not written back (defaults stay implicit).
    assert "delivery" not in json.loads(serialize_configured_subagents(
        parse_configured_subagents(_config(_api_row(review_eligible=True)))
    ))["items"][0]
    with pytest.raises(ValueError, match="delivery must be native or packet"):
        parse_configured_subagents(_config(_api_row(delivery="courier")))


def test_delivery_on_a_session_row_is_refused_a_session_always_retrieves():
    with pytest.raises(ValueError, match="delivery is meaningful only for api_model"):
        parse_configured_subagents(_config(_row(delivery="packet", review_eligible=True)))
    with pytest.raises(ValueError, match="delivery is meaningful only for api_model"):
        parse_configured_subagents(_config(_row(delivery="native")))


def test_minted_from_round_trips_and_rejects_unknown_provenance():
    for value in ("review_lane", "factory_default"):
        config = parse_configured_subagents(_config(_api_row(review_eligible=True, minted_from=value)))
        assert config.items[0].minted_from == value
        assert json.loads(serialize_configured_subagents(config))["items"][0]["minted_from"] == value
    assert parse_configured_subagents(_config(_api_row())).items[0].minted_from == ""
    with pytest.raises(ValueError, match="minted_from"):
        parse_configured_subagents(_config(_api_row(minted_from="wizard")))


def test_pre_pool_documents_serialize_byte_identically():
    """Defaults are not written: a document saved before the pool fields
    existed round-trips to the same bytes, so no install is rewritten by the
    mere presence of the new fields."""
    old_document = json.dumps({"enabled": True, "items": [
        {"subagent_id": "builder", "recommended_use": "Use for substantial implementation.",
         "route": {"kind": "agent_session", "target_id": "codex=gpt-5.6-sol", "credential_profile_id": ""},
         "effort": "medium", "access": "full"},
        {"subagent_id": "critic", "recommended_use": "Use for review.",
         "route": {"kind": "api_model", "target_id": "openai/gpt-5.5"}},
    ]}, ensure_ascii=False, separators=(",", ":"))
    assert serialize_configured_subagents(parse_configured_subagents(old_document)) == old_document
    assert "review_eligible" not in old_document and "delivery" not in old_document


def test_unique_engines_allows_marked_twins_and_a_minted_row_beside_the_owners():
    from ouroboros.configured_subagents import validate_unique_engines

    def twins(first: dict, second: dict):
        return parse_configured_subagents(_config(_api_row("one", **first), _api_row("two", **second)))

    # The same engine twice is refused on save...
    with pytest.raises(ValueError, match="runs the same engine"):
        validate_unique_engines(twins({}, {}), {})
    # ...unless BOTH seats are review-eligible (one engine judging twice)...
    validate_unique_engines(twins({"review_eligible": True}, {"review_eligible": True, "delivery": "packet"}), {})
    # ...or at least one of them is a row the runtime minted: beside the owner's own row...
    validate_unique_engines(twins({}, {"review_eligible": True, "minted_from": "factory_default"}), {})
    # ...or beside its own reviewer row (M4: a former advisory/deep seat coinciding with a
    # triad seat gives one marked reviewer and one unmarked helper, both minted; two helpers too).
    validate_unique_engines(twins({"review_eligible": True, "minted_from": "review_lane"}, {"minted_from": "review_lane"}), {})
    validate_unique_engines(twins({"minted_from": "review_lane"}, {"minted_from": "review_lane"}), {})
    # Two rows the owner authored stay refused, marked or not.
    with pytest.raises(ValueError, match="runs the same engine"):
        validate_unique_engines(twins({}, {"review_eligible": True}), {})


def test_legacy_name_is_accepted_and_dropped_never_fabricated():
    """1=A: identity is the neutral id + derived facts; a legacy `name`
    parses and is dropped, nothing invents a title-cased label, and a
    non-string value still refuses typed."""
    row = _row("owner_builder")
    row.pop("name")
    parsed = parse_configured_subagents(_config(row))
    assert parsed.items[0].name == ""

    row["name"] = "Legacy Label"
    parsed = parse_configured_subagents(_config(row))
    assert parsed.items[0].name == ""
    assert '"name"' not in serialize_configured_subagents(parsed)

    row["name"] = 7
    with pytest.raises(ValueError, match="name must be a string"):
        parse_configured_subagents(_config(row))


def test_valid_new_setting_wins_over_every_legacy_selector():
    raw = _config(_row("new"), enabled=False)
    resolution = resolve_configured_subagents(
        {
            SUBAGENTS_SETTING: json.dumps(raw),
            "OUROBOROS_SUBAGENT_HARNESS": "claude=claude-opus-5:high",
            "OUROBOROS_MODEL_HEAVY": "openai/gpt-5.6-sol",
        }
    )

    assert resolution.source == SOURCE_CONFIGURED
    assert resolution.config is not None
    assert resolution.config.enabled is False
    assert [row.subagent_id for row in resolution.config.items] == ["new"]


@pytest.mark.parametrize("source", [SOURCE_ONBOARDING_DEFAULT, SOURCE_LEGACY_MIGRATED])
def test_exact_preset_receipt_preserves_source_until_owner_edits_the_rows(source):
    raw = _config(_row("generated"))
    parsed = parse_configured_subagents(raw)
    receipt = {
        "source": source,
        "available_subagents_fingerprint": configured_subagents_fingerprint(parsed),
    }
    settings = {
        SUBAGENTS_SETTING: json.dumps(raw),
        SUBAGENTS_RECEIPT_KEY: json.dumps(receipt),
    }

    generated = resolve_configured_subagents(settings)
    assert generated.source == source

    edited = json.loads(settings[SUBAGENTS_SETTING])
    # `name` is retired and dropped on parse, so editing it can no longer
    # count as an owner edit; a semantic-field edit still flips the source.
    edited["items"][0]["recommended_use"] = "Owner edited"
    settings[SUBAGENTS_SETTING] = json.dumps(edited)
    configured = resolve_configured_subagents(settings)
    assert configured.source == SOURCE_CONFIGURED


def test_preset_receipt_survives_the_name_retirement_via_its_embedded_rows():
    """A receipt written before `name` retired hashed a serialization that
    carried that key; those bytes are unrecoverable after parse. Provenance
    must survive on an UNTOUCHED install through the receipt's own embedded
    rows — while any owner edit still downgrades, and a receipt with neither
    a matching fingerprint nor embedded rows never relabels anything."""
    raw = _config(_row("generated"))
    receipt = {
        "source": SOURCE_ONBOARDING_DEFAULT,
        "available_subagents_fingerprint": "sha-of-a-serialization-that-carried-name",
        "available_subagents": _config(_row("generated")),
    }
    settings = {
        SUBAGENTS_SETTING: json.dumps(raw),
        SUBAGENTS_RECEIPT_KEY: json.dumps(receipt),
    }
    assert resolve_configured_subagents(settings).source == SOURCE_ONBOARDING_DEFAULT

    edited = _config(_row("generated", recommended_use="Owner edited."))
    settings[SUBAGENTS_SETTING] = json.dumps(edited)
    assert resolve_configured_subagents(settings).source == SOURCE_CONFIGURED

    bare = {
        "source": SOURCE_ONBOARDING_DEFAULT,
        "available_subagents_fingerprint": "stale",
    }
    settings = {
        SUBAGENTS_SETTING: json.dumps(raw),
        SUBAGENTS_RECEIPT_KEY: json.dumps(bare),
    }
    assert resolve_configured_subagents(settings).source == SOURCE_CONFIGURED


@pytest.mark.parametrize("receipt", [
    "not-json",
    {"source": SOURCE_ONBOARDING_DEFAULT, "available_subagents_fingerprint": "wrong"},
    {"source": "invented", "available_subagents_fingerprint": "unused"},
])
def test_untrusted_preset_receipt_never_relabels_owner_configuration(receipt):
    raw = _config(_row("owner"))
    resolution = resolve_configured_subagents({
        SUBAGENTS_SETTING: raw,
        SUBAGENTS_RECEIPT_KEY: (
            receipt if isinstance(receipt, str) else json.dumps(receipt)
        ),
    })
    assert resolution.source == SOURCE_CONFIGURED


def test_legacy_singleton_and_account_pin_migrate_without_persisting(
    _clean_subagent_env,
):
    settings = {
        "OUROBOROS_SUBAGENT_HARNESS": "claude=claude-opus-5:high",
        "OUROBOROS_SUBAGENT_PROFILE": "owner-account",
        "OUROBOROS_MODEL_HEAVY": "openai/gpt-5.6-sol",
        "OUROBOROS_MODEL_LIGHT": "openai/gpt-5.6-luna",
        "OPENROUTER_API_KEY": "configured",
    }
    resolution = resolve_configured_subagents(settings)

    assert resolution.source == SOURCE_LEGACY_MIGRATED
    assert SUBAGENTS_SETTING not in settings
    assert resolution.config is not None and resolution.config.enabled is True
    primary = resolution.config.items[0]
    assert primary.route.target_id == "claude=claude-opus-5"
    assert primary.route.credential_profile_id == "owner-account"
    assert primary.effort == "high"
    assert [row.route.target_id for row in resolution.config.items[1:]] == [
        "openai/gpt-5.6-sol",
        "openai/gpt-5.6-luna",
    ]


def test_legacy_off_is_explicit_false_and_never_becomes_default_candidate(
    _clean_subagent_env,
):
    candidate = parse_configured_subagents(_config(_row("candidate")))
    resolution = resolve_configured_subagents(
        {"OUROBOROS_SUBAGENT_HARNESS": " OFF "},
        default_candidate=candidate,
    )

    assert resolution.source == SOURCE_LEGACY_MIGRATED
    assert resolution.config is not None
    assert resolution.config.enabled is False
    assert resolution.config.items == ()


def test_legacy_off_preserves_custom_heavy_rows_without_reenabling_defaults():
    candidate = parse_configured_subagents(_config(_row("must-not-default")))
    resolution = resolve_configured_subagents(
        {
            "OUROBOROS_SUBAGENT_HARNESS": "off",
            "OUROBOROS_MODEL_HEAVY": "owner/custom-heavy",
        },
        default_candidate=candidate,
    )

    assert resolution.config is not None
    assert resolution.config.enabled is False
    assert [row.subagent_id for row in resolution.config.items] == ["legacy-heavy"]
    assert resolution.config.items[0].route.target_id == "owner/custom-heavy"


def test_empty_is_undecided_and_candidate_remains_unsaved(_clean_subagent_env):
    settings = {"OUROBOROS_SUBAGENT_HARNESS": ""}
    candidate = parse_configured_subagents(_config(_row("candidate")))
    resolution = resolve_configured_subagents(settings, default_candidate=candidate)

    assert resolution.source == SOURCE_UNDECIDED
    assert resolution.config == candidate
    assert settings["OUROBOROS_SUBAGENT_HARNESS"] == ""
    assert SUBAGENTS_SETTING not in settings


def test_malformed_nonempty_new_or_legacy_bytes_fail_closed_and_are_preserved():
    bad_new = "{not-json"
    new_resolution = resolve_configured_subagents({SUBAGENTS_SETTING: bad_new})
    legacy_resolution = resolve_configured_subagents(
        {
            "OUROBOROS_SUBAGENT_HARNESS": "=no-harness",
        }
    )

    assert new_resolution.source == SOURCE_INVALID
    assert new_resolution.raw == bad_new
    assert new_resolution.config is None
    assert legacy_resolution.source == SOURCE_INVALID
    assert legacy_resolution.raw == "=no-harness"
    assert legacy_resolution.config is None


def test_legacy_light_requires_a_truthful_provider_but_custom_heavy_is_preserved():
    resolution = resolve_configured_subagents(
        {
            "OUROBOROS_SUBAGENT_HARNESS": "codex=gpt-5.6-sol",
            "OUROBOROS_MODEL_HEAVY": "owner/custom-heavy",
            "OUROBOROS_MODEL_LIGHT": "openai::gpt-5.6-luna",
        }
    )

    assert resolution.config is not None
    assert [row.route.target_id for row in resolution.config.items] == [
        "codex=gpt-5.6-sol",
        "owner/custom-heavy",
    ]


def test_custom_heavy_without_singleton_is_an_unsaved_undecided_migration_candidate(
    _clean_subagent_env,
):
    settings = {"OUROBOROS_MODEL_HEAVY": "owner/custom-heavy"}
    resolution = resolve_configured_subagents(settings)

    assert resolution.source == SOURCE_UNDECIDED
    assert resolution.config is not None
    assert [row.route.target_id for row in resolution.config.items] == [
        "owner/custom-heavy",
    ]
    assert SUBAGENTS_SETTING not in settings


def test_saved_local_heavy_intent_survives_a_temporarily_missing_source():
    resolution = resolve_configured_subagents({
        "OUROBOROS_MODEL_HEAVY": "owner-model",
        "USE_LOCAL_HEAVY": True,
        "LOCAL_MODEL_SOURCE": "",
    })

    assert resolution.config is not None
    assert resolution.config.items[0].route.target_id == "owner-model (local)"


def test_legacy_code_plus_local_flag_migrates_to_an_explicit_local_actor():
    settings = {
        "OUROBOROS_MODEL_CODE": "openai/gpt-5.4-pro",
        "USE_LOCAL_CODE": True,
    }
    migrate_legacy_slot_keys(settings)
    normalized, changed, changed_keys = apply_runtime_provider_defaults(settings)
    resolution = resolve_configured_subagents(normalized)

    assert not changed
    assert changed_keys == []
    assert "OUROBOROS_MODEL_CODE" not in normalized
    assert "USE_LOCAL_CODE" not in normalized
    assert resolution.config is not None
    assert [(row.subagent_id, row.route.target_id) for row in resolution.config.items] == [
        ("legacy-heavy", "openai/gpt-5.4-pro (local)"),
    ]


def test_canonical_candidate_precedes_and_deduplicates_legacy_model_rows():
    candidate = parse_configured_subagents(_config(
        _row("primary-builder", route={
            "kind": "agent_session",
            "target_id": "claude=claude-opus-5",
            "credential_profile_id": "",
        }),
        _row("fast-scout", route={
            "kind": "api_model",
            "target_id": "openai/gpt-5.6-luna",
        }),
    ))
    resolution = resolve_configured_subagents({
        "OUROBOROS_SUBAGENT_HARNESS": "claude=claude-opus-5",
        "OUROBOROS_MODEL_HEAVY": "owner/custom-heavy",
        "OUROBOROS_MODEL_LIGHT": "openai/gpt-5.6-luna",
        "OPENROUTER_API_KEY": "configured",
    }, default_candidate=candidate)

    assert resolution.config is not None
    assert [row.route.target_id for row in resolution.config.items] == [
        "claude=claude-opus-5",
        "openai/gpt-5.6-luna",
        "owner/custom-heavy",
    ]


def test_settings_legacy_singleton_uses_the_canonical_linear_compiler(
    _clean_subagent_env,
):
    settings = {
        "OUROBOROS_SUBAGENT_HARNESS": "claude=claude-opus-5:high",
        "OUROBOROS_SUBAGENT_PROFILE": "owner-account",
        "OUROBOROS_MODEL": "openai/gpt-5.6-sol",
        "OUROBOROS_MODEL_LIGHT": "openai/gpt-5.6-luna",
        "OUROBOROS_MODEL_HEAVY": "owner/custom-heavy",
        "OPENROUTER_API_KEY": "configured",
    }

    resolution, diagnostics = resolve_settings_subagent_candidate(settings)

    assert diagnostics == ()
    assert resolution.source == SOURCE_LEGACY_MIGRATED
    assert resolution.config is not None
    assert [
        (
            row.subagent_id,
            row.route.target_id,
            row.route.credential_profile_id,
        )
        for row in resolution.config.items
    ] == [
        ("primary-builder", "claude=claude-opus-5", "owner-account"),
        ("fast-scout", "openai/gpt-5.6-luna", ""),
        ("independent-perspective", "openai/gpt-5.6-sol", ""),
        # The draft's configured OpenRouter adds its helpers (owner, 2026-11-16).
        *((row_id, model, "") for row_id, model, _use in OPENROUTER_HELPER_DEFAULTS),
        ("legacy-heavy", "owner/custom-heavy", ""),
    ]
    assert all(row.name == "" for row in resolution.config.items)

    duplicate_heavy = dict(settings)
    duplicate_heavy["OUROBOROS_MODEL_HEAVY"] = "openai/gpt-5.6-sol"
    deduplicated, _diagnostics = resolve_settings_subagent_candidate(duplicate_heavy)
    assert deduplicated.config is not None
    assert [row.subagent_id for row in deduplicated.config.items] == [
        "primary-builder",
        "fast-scout",
        "independent-perspective",
        *(row_id for row_id, _model, _use in OPENROUTER_HELPER_DEFAULTS),
    ]


@pytest.mark.parametrize("box, scout", [(True, "openai/gpt-5.6-sol (local)"), (False, "openai/gpt-5.6-sol")])
def test_a_migrated_light_stand_in_runs_where_an_empty_light_runs(_clean_subagent_env, box, scout):
    """The legacy migration's `fast-scout` stands in for the Light slot. An empty Light is Main's model on the lane
    the one rule gives it (route_choice.following_route): the local runtime when its own box is ticked under a cloud
    Main, Main's own route otherwise."""
    settings = {"OUROBOROS_SUBAGENT_HARNESS": "claude=claude-opus-5:high", "OUROBOROS_MODEL": "openai/gpt-5.6-sol",
                "OPENROUTER_API_KEY": "configured", "LOCAL_MODEL_SOURCE": "org/model.gguf", "USE_LOCAL_LIGHT": box}

    resolution = resolve_configured_subagents(settings)  # the migration's own compiler (_append_legacy_model_rows)

    assert resolution.config is not None
    assert dict((row.subagent_id, row.route.target_id) for row in resolution.config.items)["fast-scout"] == scout


def test_row_enabled_defaults_true_and_only_a_false_row_changes_the_saved_bytes():
    """The per-row owner switch is additive: an existing roster's canonical
    serialization — and every fingerprint, receipt and snapshot bound to it —
    is byte-identical after the field exists, because `true` is omitted."""
    legacy_bytes = _config(_row("builder"))
    legacy = parse_configured_subagents(legacy_bytes)
    assert legacy.items[0].enabled is True
    assert "enabled" not in serialize_configured_subagents(legacy).split('"items"')[1]

    explicit_true = parse_configured_subagents(_config(_row("builder", enabled=True)))
    assert serialize_configured_subagents(explicit_true) == serialize_configured_subagents(legacy)
    assert configured_subagents_fingerprint(explicit_true) == configured_subagents_fingerprint(legacy)

    off = parse_configured_subagents(_config(_row("builder", enabled=False)))
    assert off.items[0].enabled is False
    assert json.loads(serialize_configured_subagents(off))["items"][0]["enabled"] is False
    assert configured_subagents_fingerprint(off) != configured_subagents_fingerprint(legacy)

    # A switched-off row keeps its complete configuration through the round trip.
    round_tripped = parse_configured_subagents(serialize_configured_subagents(off))
    assert round_tripped == off
    assert round_tripped.items[0].route.target_id == "codex=gpt-5.6-sol"
    assert round_tripped.items[0].effort == "medium"


@pytest.mark.parametrize("value", ["false", 0, {}])
def test_a_nonboolean_row_enabled_is_refused_rather_than_coerced(value):
    with pytest.raises(ValueError, match=r"enabled must be a boolean"):
        parse_configured_subagents(_config(_row("builder", enabled=value)))


def test_the_row_switch_and_the_list_level_switch_are_independent():
    both_axes = parse_configured_subagents(
        _config(_row("a"), _row("b", enabled=False), enabled=False)
    )
    assert both_axes.enabled is False
    assert [row.enabled for row in both_axes.items] == [True, False]

    list_on = parse_configured_subagents(
        _config(_row("a"), _row("b", enabled=False), enabled=True)
    )
    assert list_on.enabled is True
    assert [row.enabled for row in list_on.items] == [True, False]


# --- a ``family/<key>`` model (owner decision 2026-12-03): saved and reopened as the row's own bytes ---


def _family_setting(target, effort=None, review=False):
    row = {"subagent_id": "neon", "recommended_use": "Review.", "enabled": True, "access": "full",
           "route": {"kind": "agent_session", "target_id": target}}
    if effort is not None:
        row["effort"] = effort
    if review:
        row["review_eligible"] = True
    return {"enabled": True, "items": [row]}


@pytest.mark.parametrize("target", ["agy=family/gemini-4-neon", "cursor=family/grok-4.7"])
@pytest.mark.parametrize("effort", [None, "low"])
def test_a_family_row_round_trips_byte_for_byte_with_inherited_or_pinned_effort(target, effort):
    config = parse_configured_subagents(_family_setting(target, effort))
    [row] = config.items
    assert (row.route.target_id, row.effort) == (target, effort or "")
    text = serialize_configured_subagents(config)
    again = json.loads(text)["items"][0]
    assert again["route"]["target_id"] == target
    assert again.get("effort", "") == (effort or "")
    assert normalize_configured_subagents(json.loads(text))[1] == text, "reopen and save change no byte"


@pytest.mark.parametrize("target", ["agy=gemini-4-neon-high", "cursor=grok-4.7-xhigh-fast"])
def test_saved_exact_pins_reopen_unchanged(target):
    [row] = parse_configured_subagents(_family_setting(target)).items
    assert row.route.target_id == target
    with pytest.raises(ValueError, match="conflicts with compound route effort"):
        parse_configured_subagents(_family_setting(target, "low"))


@pytest.mark.parametrize("model", ["family/", "\ufefffamily/grok-4.7", "family/\ufeffgrok-4.7", "family/grok-4.7\ufeff"])
def test_a_selector_without_a_family_is_refused_at_save(model):
    """What the page refuses to reopen (``/\\s/`` on the whole target, U+FEFF included, which Python's
    ``isspace`` misses) is never saved."""
    with pytest.raises(ValueError, match=f"{SUBAGENTS_SETTING}: .* which is not a family selector"):
        parse_configured_subagents(_family_setting(f"cursor={model}"))


def test_a_family_row_and_an_ordinary_agent_save_and_reopen_together():
    rows = {"enabled": True, "items": [_family_setting("cursor=family/grok-4.7")["items"][0], {
        "subagent_id": "plain", "recommended_use": "Work.", "enabled": True, "access": "readonly",
        "route": {"kind": "agent_session", "target_id": "claude=claude-opus-5-5"}}]}
    text = serialize_configured_subagents(parse_configured_subagents(rows))
    assert [row["route"]["target_id"] for row in json.loads(text)["items"]] == [
        "cursor=family/grok-4.7", "claude=claude-opus-5-5"]
    assert normalize_configured_subagents(json.loads(text))[1] == text


# --- a ``context/<window>/<level id>`` model (owner request 2026-12-15): the Cursor window selector's codec FORM
# is refused at save when malformed, saved byte for byte when well formed, and on other harnesses the same string
# is an ordinary manual id (engine INV-104) ---


@pytest.mark.parametrize("target", ["cursor=context/1m/gemini-4-neon-xhigh", "cursor=context/300k/grok-4.7-xhigh",
                                    "cursor=context/1m/gemini/4-neon-xhigh"])
def test_a_context_window_row_round_trips_byte_for_byte(target):
    config = parse_configured_subagents(_family_setting(target))
    [row] = config.items
    assert row.route.target_id == target
    text = serialize_configured_subagents(config)
    assert json.loads(text)["items"][0]["route"]["target_id"] == target
    assert normalize_configured_subagents(json.loads(text))[1] == text, "reopen and save change no byte"


@pytest.mark.parametrize("model", [
    "context/", "context/1m", "context/1m/", "context//gemini-4-neon-xhigh", "context/1M/gemini-4-neon-xhigh",
    "context/1m/gemini-4-neon", "context/1m/gemini-4-neon-xhigh-fast", "context/1m/xhigh",
    "context/1m/gemini-xhigh-neon", "context/1m/gemini-4-neon-high-xhigh",
    "context/1m/gemini-4-neon-xhigh\ufeff", "\ufeffcontext/1m/gemini-4-neon-xhigh",
    "context/1m/gemini-4-[neon]-xhigh", "context/1m/gemini-4,neon-xhigh",
])
def test_a_structurally_broken_context_window_selector_is_refused_at_save(model):
    with pytest.raises(ValueError, match=f"{SUBAGENTS_SETTING}: .* which is not a context selector"):
        parse_configured_subagents(_family_setting(f"cursor={model}"))


def test_cursor_windows_keep_the_session_target_grammar():
    # The outer target is stripped; a second '=' is refused before checking the selector.
    target = "cursor=context/1m/gemini-4-neon-xhigh"
    [row] = parse_configured_subagents(_family_setting(target + " ")).items
    assert row.route.target_id == target
    with pytest.raises(ValueError, match="session target must contain at most one '='"):
        parse_configured_subagents(_family_setting("cursor=context/1m/gemini-4=neon-xhigh"))


def test_a_context_window_string_on_another_harness_is_an_ordinary_manual_id():
    [row] = parse_configured_subagents(_family_setting("agy=context/1m/gemini-4-neon-xhigh")).items
    assert row.route.target_id == "agy=context/1m/gemini-4-neon-xhigh"
