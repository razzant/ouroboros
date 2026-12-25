"""Frozen selections and ceilings for authority checks, with no live place connection."""

from tests.frozen_presence_authority import build_presence_capability_ceiling
from tests.frozen_presence_capabilities import PresenceProfileResolution, PresenceSelection
from tests.frozen_presence_runtime import ResolvedPresenceRuntime


def _resolution(*targets, required=True):
    return PresenceProfileResolution(
        active=tuple(PresenceSelection(str(index + 1) * 64, target) for index, target in enumerate(targets)),
        missing_required=() if required else (object(),),
        missing_optional=(),
        orphaned=(),
        runtime=ResolvedPresenceRuntime("main", 10, 10, False),
        profile_fingerprint="a" * 64,
        selection_fingerprint="b" * 64,
        required_selections_present=required,
    )


def _ceiling(*targets):
    return build_presence_capability_ceiling(
        skill_name="community-helper", skill_content_hash="c" * 64,
        state_fingerprint="d" * 64, resolution=_resolution(*targets),
    )
