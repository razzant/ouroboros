"""The named OpenAI-compatible profiles and their shared key-to-endpoint binding."""
from __future__ import annotations

from collections.abc import Mapping

from ouroboros import hopscotch, kimi_code, kimi_payg, qwencloud

KIND = "openai-compatible"
_ADDRESSES = {qwencloud.PROFILE: qwencloud.qwencloud_address, kimi_code.PROFILE: kimi_code.kimi_code_address,
              kimi_payg.PROFILE: kimi_payg.kimi_payg_address, hopscotch.PROFILE: hopscotch.hopscotch_address}
_ADDRESS_ERRORS = {
    qwencloud.PROFILE: qwencloud.invalid_address_message(),
    kimi_code.PROFILE: f"Kimi Code needs its membership Base URL, {kimi_code.BASE_URL}",
    kimi_payg.PROFILE: f"Kimi Open Platform needs its pay-as-you-go Base URL, {kimi_payg.BASE_URL}",
    hopscotch.PROFILE: f"Hopscotch needs its own Base URL, {hopscotch.BASE_URL}",
}


def profile_error(word: object) -> str:
    return ("" if isinstance(word, str) and (not word.strip() or word.strip().lower() in _ADDRESSES)
            else f"profile must be {', '.join(_ADDRESSES)}")


def profile_of(row: Mapping | None) -> str:
    if not row or str(row.get("kind") or row.get("provider") or "").strip() != KIND:
        return ""
    name = str(row.get("profile") or "").strip().lower()
    return name if name in _ADDRESSES else ""


def profile_address(profile: str, base_url: object) -> str:
    return _ADDRESSES[profile](base_url)


def endpoint_refusal(profile: str) -> str:
    return f"not_a_{profile.replace('-', '_')}_endpoint"


def row_error(row: Mapping) -> str:
    if error := profile_error(row.get("profile", "")):
        return error
    profile = profile_of(row)
    if profile and not profile_address(profile, row.get("base_url")):
        return _ADDRESS_ERRORS[profile]
    return ""


def canonical_row(row: Mapping) -> dict:
    if profile := profile_of(row):
        return {**row, "profile": profile, "base_url": profile_address(profile, row.get("base_url"))}
    return {key: value for key, value in row.items() if key != "profile"}


def key_move_profile(before: Mapping | None, after: Mapping | None) -> str:
    """Profile whose saved key would cross a profile/endpoint change, or ''."""
    old, new = profile_of(before), profile_of(after)
    if old != new:
        return old or new
    if not old:
        return ""
    address = profile_address(new, after.get("base_url"))
    return old if address and address != profile_address(old, before.get("base_url")) else ""


def target_profile(provider: str, get, connection: str) -> dict:
    profile = profile_of({"kind": provider, "profile": get("profile", "")}) if connection else ""
    if not profile:
        return {}
    url = get("base_url", "")
    if not url or profile_address(profile, url) != url:
        from ouroboros.llm_attempt import ConnectionUnavailable

        raise ConnectionUnavailable(f"{KIND}@{connection}", endpoint_refusal(profile))
    target = {"profile": profile, "follow_redirects": False}
    if profile == kimi_code.PROFILE:
        from ouroboros.net_transport import ouroboros_client_headers

        target.update(default_headers=ouroboros_client_headers())
    return target
