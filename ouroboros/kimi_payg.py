"""Kimi Open Platform: pay-per-token Chat, not Kimi Code membership.

https://platform.kimi.ai/docs/api/{models-overview,chat,list-models} (2026-12-20,
docs only): K3 uses max_completion_tokens, preserved thinking, low/high/max
(default max); K2.6 and K2.7 Code have no effort field. Both generations
fix temperature. Recheck on model retirement or a contrary response: stale
rules could omit a newly supported option. Unlisted IDs stay generic.
"""

PROFILE = "kimi-payg"
BASE_URL = "https://api.moonshot.ai/v1"
K3_MODELS = frozenset({"kimi-k3", "kimi-k3.1-pro", "kimi-k3.1-pro-highspeed"})
# Preserved Thinking is always on for both K2.7 variants, but not by default on K2.6.
K27_MODELS = frozenset({"kimi-k2.7-code", "kimi-k2.7-code-highspeed"})
K2_MODELS = K27_MODELS | {"kimi-k2.6"}


def kimi_payg_address(value: object) -> str:
    return BASE_URL if isinstance(value, str) and value.strip() == BASE_URL else ""


def is_kimi_payg_target(target: dict | None) -> bool:
    return bool(target and target.get("provider") == "openai-compatible" and target.get("profile") == PROFILE)


def payg_k3(target: dict) -> bool:
    return is_kimi_payg_target(target) and target.get("resolved_model") in K3_MODELS
