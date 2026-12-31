"""A version switch reads this declaration without importing the destination's code."""
import json
from pathlib import Path

from ouroboros import compatible_profiles, model_slots, provider_models, route_choice


def test_project_model_capability_matches_this_body():
    def unique_fields(pairs):
        fields = dict(pairs)
        assert len(fields) == len(pairs)
        return fields

    path = Path(__file__).resolve().parents[1] / "ouroboros/project_model_capability.json"
    declared = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    assert type(declared["version"]) is int and declared["version"] == 1
    expected = {
        "reads": {
            "room_model", "room_tier", "work_tier", "chosen_follow", "cited_lead", "rules",
            "remote_consent", "remote_media", "consent_wait_or_fallback", "local_fallback_only", "compatible_fallback",
            "exact_ultrafast", "bound_tier", "bound_room_tier", "bound_helper_tier", "bound_role_tier",
            "accepted_bound_tier", "helper_override", "ignores_connection_tier",
        },
        "providers": provider_models.ROUTE_KINDS,
        "profiles": compatible_profiles._ADDRESSES,
        "lead_sources": ("main", *route_choice.LEAD_SOURCES),
        "tiers": model_slots.CALL_TIERS,
    }
    assert declared.keys() == {"version", *expected}
    for key, words in expected.items():
        assert isinstance(declared[key], list)
        assert sorted(declared[key]) == sorted(words), key
