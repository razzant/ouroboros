"""Hopscotch: a gateway with one OpenAI-compatible endpoint, a Bearer key and pinned ``vendor/model`` ids.

These rules belong to this profile alone; an ordinary compatible key saved at the same address keeps the standard
fields and the owner's cache tier.

- A platform key refuses a one-hour cache mark anywhere in the request and names only ``tools``; a key of the
  provider's own may take it (https://docs.hopscotchlabs.ai/api-reference/parameters, read 2026-12-23). An hour
  leaves as five minutes. Recheck when that page changes: a stale rule only pays for the prefix again sooner.
- The two GLM ids use Z.ai's effort tiers and automatic cache. Rob Palumbo reported HTTP 400 without a named field
  for ``medium`` on both (#5878, 2026-12-21). On GLM-5.3 he also confirmed two streamed turns with a tool on
  ``low`` and ``high`` (2026-12-22). Request-wire recovery cannot act on an unnamed field.
  Recheck with one ``medium`` send per id: a stale map keeps turning it into ``high`` (``reasoning_effort_clamped``).
"""

PROFILE = "hopscotch"
BASE_URL = "https://api.hopscotchlabs.ai/v1"
ZAI_TEXT_MODEL = "z-ai/glm-5.3"
ZAI_MODELS = (ZAI_TEXT_MODEL, "z-ai/glm-5.3-flash")  # these exact ids; another vendor's or version's row is ordinary


def hopscotch_address(value: object) -> str:
    return BASE_URL if isinstance(value, str) and value.strip() == BASE_URL else ""


def is_hopscotch_target(target: dict | None) -> bool:
    return bool(target and target.get("provider") == "openai-compatible" and target.get("profile") == PROFILE)


def zai_dialect(target: dict | None) -> bool:
    return is_hopscotch_target(target) and target.get("resolved_model") in ZAI_MODELS


def glm_text_roles(model: str, rows: list[dict]) -> None:
    """Fold text on the scrubbed send copy only. Both GLMs require system and assistant strings; Flash also
    accepts user arrays (https://docs.z.ai/api-reference/llm/chat-completion.md, read 2026-12-24). The leading
    system message was joined earlier for fit and block attribution. Never drop media to make a string."""
    for row in rows:
        role, content = row.get("role"), row.get("content")
        if role == "assistant" and content is None and row.get("tool_calls"):
            row["content"] = ""
        elif (role in ("system", "assistant") or role == "user" and model == ZAI_TEXT_MODEL) and isinstance(content, list):
            if all(isinstance(part, dict) and (part.get("type") or "text") == "text"
                   and isinstance(part.get("text"), str) for part in content):
                row["content"] = "".join(part["text"] for part in content)


def lists_chat(item: dict) -> bool:
    """Whether a ``/models`` row may serve chat: one naming other surfaces only does not; one naming none stays."""
    block = item.get("uniblock")
    families = block.get("endpoint_families") if isinstance(block, dict) else None
    return not isinstance(families, list) or not families or "chat_completions" in families
