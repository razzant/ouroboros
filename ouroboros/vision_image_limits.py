"""Known image limits of the selected wire route, applied before image identity.

Limits here come from two verified wire contracts: the direct Anthropic API
and Claudexor's Claude Code adapter. Other routes retain unknown limits.

Source (checked 2026-10-09, updated 2026-12-18 for >20-image requests):
https://platform.claude.com/docs/en/build-with-claude/vision
The direct API accepts JPEG/PNG/GIF/WebP, up to 10 MB base64 per image, 8000 pixels per side
for <=20 images per request, and 2000 pixels per side when a request carries >20 images.
The host keeps 7.5 MB raw and applies the 2000 px cap automatically whenever a direct Anthropic
request exceeds 20 images (e.g. Max mode's 25-image high-water mark). A known unsupported format
without local conversion becomes an explicit ``IMAGE_ROUTE_FORMAT_UNSUPPORTED`` route note.

Limits apply to the send copy before image hashing. A derivative carries
``_original_image_url`` (stripped before the wire): the refused-image set, caption memo
and physical capture hash the pixels actually sent, while a route change, caption
candidate or model-wait reprepare starts from the canonical image. ``vision_query``
registers its canonical preparation around the waitable send, so a wait/switch rebuilds
pixels and caption memo/refusal identity for the actual route. A caption or VLM
candidate whose known limits cannot carry the image is passed over with that reason;
one block's preparation failure stays that block's caption failure or note. No tiling
is added; a provider may still resize internally. ``own_lane_without_media`` names our own
lanes that cannot carry a video, audio or PDF original: a limit of our adapters, not a model's.

Claudexor's Claude Code model source (#859) carries an image exactly or refuses the whole request
before dispatch (its ``unsupported_input``): base64 PNG/JPEG/GIF/WebP sent inline, 5 MiB each, at
most 20 in a conversation counted over every message, tool results included; ``detail`` omitted or
``auto``. Its adapter states these, not a model. The host fits each image to them (a link or an
unconvertible format becomes a note), keeps an explicit ``auto``, drops a ``detail`` of null wherever it
stands, says beside the image that another ``detail`` was not sent (it has no equivalent there) and leaves
only the newest 20 images, so no image refuses a Main step there. An older one becomes the same exact
source-bound placeholder an evicted image has (``context_images.image_placeholder``: its own caption and
saved-file address, no file read), or a plain note when it names neither. The send copy only: the history
and the images' identities stay as they were.
"""
from __future__ import annotations

import base64
from typing import Any

from ouroboros.context_images import image_placeholder
from ouroboros.image_preparation import prepare_image_bytes


_DIRECT_ANTHROPIC_MANY_IMAGES_THRESHOLD = 20
_DIRECT_ANTHROPIC_MAX_SIDE = 8000
_DIRECT_ANTHROPIC_MANY_IMAGES_MAX_SIDE = 2000
_CLAUDE_SOURCE_MAX_BYTES = 5 * 1024 * 1024
_CLAUDE_SOURCE_MAX_IMAGES = 20
_CLAUDE_SOURCE_FORMATS = {"image/jpeg", "image/png", "image/gif", "image/webp"}
_CLAUDE_SOURCE_OLDER = ("[older image omitted from this request: Claude Code through Claudexor takes at most "
                        f"{_CLAUDE_SOURCE_MAX_IMAGES} images in a conversation, so only the newest go.]")


def _older_image_placeholder(block: dict) -> dict:
    """What stands for an image past the newest 20: its caption and saved-file address when it has either (the
    placeholder an evicted image gets, in its address-only form: this wire has no reader to promise), else the plain reason."""
    if str(block.get("_caption") or "").strip() or str(block.get("_source_path") or "").strip():
        return image_placeholder(block, reader_available=False)
    return {"type": "text", "text": _CLAUDE_SOURCE_OLDER}


def _claude_source(target: dict) -> bool:
    return target.get("provider") == "claudexor" and target.get("source") == "claude"


def _fit_claude_source(source: dict, original_url: str) -> tuple[dict, str]:
    """The pixels Claude Code's adapter takes: inline, a listed format, within 5 MiB, ``detail`` only ``auto``."""
    if not original_url.startswith("data:") or ";base64," not in original_url:
        raise ValueError("IMAGE_ROUTE_URL_UNSUPPORTED: Claude Code through Claudexor takes only images sent inline, "
                         "and this one is a link. Original retained.")
    raw = base64.b64decode(original_url.split(";base64,", 1)[1], validate=True)
    prepared = prepare_image_bytes(raw, max_bytes=_CLAUDE_SOURCE_MAX_BYTES, reason="the Claude Code image limit")
    if prepared.mime not in _CLAUDE_SOURCE_FORMATS:
        raise ValueError(f"IMAGE_ROUTE_FORMAT_UNSUPPORTED: Claude Code through Claudexor takes JPEG, PNG, GIF or WebP; "
                         f"{prepared.mime} could not be converted locally. {prepared.note} Original retained.")
    url = f"data:{prepared.mime};base64,{base64.b64encode(prepared.data).decode('ascii')}"
    nested = source["image_url"] if isinstance(source.get("image_url"), dict) else {}
    hint = nested["detail"] if nested.get("detail") is not None else source.get("detail")  # as its adapter reads it
    # A null is no hint and is never sent, beside the image (its adapter refuses it) or inside ``image_url``: that block is rebuilt without it.
    plain = hint in (None, "auto") and None not in (nested.get("detail", ""), source.get("detail", ""))
    if url == original_url and plain and source.get("type") == "image_url":
        return source, prepared.note
    changed = {key: value for key, value in source.items() if key not in {"source", "detail", "image_url", "type"}}
    changed.update(type="image_url", image_url={"url": url, **({"detail": hint} if hint == "auto" else {})})
    if url != original_url:
        changed["_original_image_url"] = original_url
    unsent = "" if hint in (None, "auto") else (
        f'The requested image detail "{hint}" was not sent: Claude Code through Claudexor takes only auto.')
    return changed, " ".join(part for part in (prepared.note, unsent) if part)


def prepare_image_block_for_route(block: dict, model: str, *, many_images: bool = False) -> tuple[dict, str]:
    from ouroboros.llm import LLMClient
    from ouroboros.vision_routing import _image_url_from_block

    # A caption candidate starts from the canonical image, not a derivative for
    # the Main route which happened to refuse it.
    original_url = block.get("_original_image_url") or _image_url_from_block(block)
    source = block
    if block.get("_original_image_url"):
        nested = block["image_url"] if isinstance(block.get("image_url"), dict) else {}
        source = {**block, "type": "image_url", "image_url": {**nested, "url": original_url}}
        source.pop("source", None)
        source.pop("_original_image_url", None)
    target = LLMClient()._resolve_remote_target(model)
    if _claude_source(target):
        return _fit_claude_source(source, original_url)
    if (target.get("provider"), target.get("base_url")) != ("anthropic", "https://api.anthropic.com/v1"):
        return source, ""
    if not original_url.startswith("data:") or ";base64," not in original_url:
        return source, ""  # URL/file-id image bytes remain owned by that remote source.
    raw = base64.b64decode(original_url.split(";base64,", 1)[1], validate=True)
    max_side = _DIRECT_ANTHROPIC_MANY_IMAGES_MAX_SIDE if many_images else _DIRECT_ANTHROPIC_MAX_SIDE
    reason = ("the direct Anthropic API >20-image dimension limit" if many_images
              else "the direct Anthropic API image limit")
    prepared = prepare_image_bytes(raw, max_bytes=7_500_000, max_side=max_side, reason=reason)
    if prepared.mime not in {"image/jpeg", "image/png", "image/gif", "image/webp"}:
        raise ValueError(f"IMAGE_ROUTE_FORMAT_UNSUPPORTED: the direct Anthropic API requires JPEG, PNG, GIF "
                         f"or WebP; {prepared.mime} could not be converted locally. {prepared.note} Original retained.")
    url = f"data:{prepared.mime};base64,{base64.b64encode(prepared.data).decode('ascii')}"
    if url == original_url:
        return source, prepared.note
    changed = {**source, "type": "image_url", "image_url": {"url": url},
               "_original_image_url": original_url}
    changed.pop("source", None)
    return changed, prepared.note


def prepare_route_images(
    messages: list[dict], model: str, *, many_images_override: bool | None = None,
) -> list[dict]:
    from ouroboros.llm import LLMClient
    from ouroboros.vision_routing import _is_image

    images = [(row, at) for row, message in enumerate(messages) if isinstance(message.get("content"), list)
              for at, block in enumerate(message["content"]) if _is_image(block)]
    many_images = (len(images) > _DIRECT_ANTHROPIC_MANY_IMAGES_THRESHOLD
                   if many_images_override is None else bool(many_images_override))
    # Fill Claude Code's allowance newest first. A rejected image costs no slot;
    # the send copy still follows the original message and block order.
    remaining = _CLAUDE_SOURCE_MAX_IMAGES if len(images) > _CLAUDE_SOURCE_MAX_IMAGES and _claude_source(
        LLMClient()._resolve_remote_target(model)) else None
    replacements = {}
    for row, at in reversed(images) if remaining is not None else images:
        block = messages[row]["content"][at]
        if remaining == 0:
            replacements[row, at] = (_older_image_placeholder(block),)
            continue
        try:
            prepared, note = (prepare_image_block_for_route(block, model, many_images=True) if many_images
                              else prepare_image_block_for_route(block, model))
        except (OSError, ValueError) as exc:
            prepared, note = {"type": "text", "text": f"[image pixels unavailable: {exc}]"}, ""
            if block.get("_source_path"):
                prepared["text"] += f" Original: {block['_source_path']}"
        if remaining is not None and _is_image(prepared):
            remaining -= 1
        if note or prepared is not block:
            replacements[row, at] = ({"type": "text", "text": note}, prepared) if note else (prepared,)
    if not replacements:
        return messages
    return [{**message, "content": [part for at, block in enumerate(message["content"])
                                   for part in replacements.get((row, at), (block,))]}
            if isinstance(message.get("content"), list) else message for row, message in enumerate(messages)]


def prepare_query_images(images: Any, model: str) -> list[dict]:
    from ouroboros.llm import LLMClient
    from ouroboros.vision_routing import _image_url_from_block

    img_list = list(images)
    many_images = len(img_list) > _DIRECT_ANTHROPIC_MANY_IMAGES_THRESHOLD
    if len(img_list) > _CLAUDE_SOURCE_MAX_IMAGES and _claude_source(LLMClient()._resolve_remote_target(model)):
        raise ValueError(f"IMAGE_ROUTE_TOO_MANY: Claude Code through Claudexor takes at most "
                         f"{_CLAUDE_SOURCE_MAX_IMAGES} images in a request; this one has {len(img_list)}.")
    result = []
    for image in img_list:
        if image.get("url"):
            url = image["url"]
        else:
            url = f"data:{image.get('mime', 'image/png')};base64,{image.get('base64', '')}"
        source = {"type": "image_url", "image_url": {"url": url}}
        if image.get("_original_image_url"):
            source["_original_image_url"] = image["_original_image_url"]
        prepared, note = prepare_image_block_for_route(source, model, many_images=many_images)
        prepared_url = _image_url_from_block(prepared)
        result.append(dict(image) if prepared_url == url else {
            "url": prepared_url, "_original_image_url": image.get("_original_image_url") or url,
            "note": " ".join(part for part in (image.get("note"), note) if part)})
    return result


def refusal_identity(error: BaseException, model: str, fallback: Any) -> tuple[str, Any, list]:
    """``(route, refusal, digests)`` of a failed ``vision_query``: the route actually asked and,
    for a completed image refusal, the pixels it was actually sent (capture, receipt, then
    ``fallback(route)``). Accounting may spell a model provider/model, which would resolve as
    OpenRouter; the wait controller's route key wins."""
    from ouroboros.vision_routing import candidate_images, completed_image_refusal

    receipt = getattr(error, "vision_query_receipt", None) or {}
    model = str(receipt.get("model") or (getattr(error, "model_role_route", None) or {}).get("model") or model)
    refusal = completed_image_refusal(error)
    if refusal is None:
        return model, None, []
    digests = candidate_images(getattr(error, "physical_attempt_capture", None))
    return model, refusal, digests if digests is not None else receipt.get("digests") or fallback(model)


def sent_caption_identity(usage: Any, model: str, key: str, note: str) -> tuple[str, str, str]:
    """``(route, memo key, note)`` of the pixels a possibly wait-switched caption call sent.

    A caption without exactly one image has no reusable pixel identity."""
    receipt = (usage if isinstance(usage, dict) else {}).get("_vision_query_receipt") or {}
    if not receipt:
        return model, key, note
    model, digests = str(receipt.get("model") or model), receipt.get("digests") or []
    return model, f"{digests[0]}|{model}|v1" if len(digests) == 1 else "", str(receipt.get("note") or "")


def query_image_messages(prompt: str, images: list[dict], media: Any = ()) -> list[dict]:
    """Preserve the original input across a VLM wait that selects a new route; ``media`` parts
    (``tools/vision_media``: a video, audio or PDF original) follow the images unchanged."""
    from ouroboros.vision_routing import query_image_url

    content = [{"type": "text", "text": prompt}]
    for image in images:
        if "url" not in image and "base64" not in image:
            continue
        if image.get("note"):
            content.append({"type": "text", "text": image["note"]})
        block = {"type": "image_url", "image_url": {"url": query_image_url(image)}}
        if image.get("_original_image_url"):
            block["_original_image_url"] = image["_original_image_url"]
        content.append(block)
    content.extend(dict(part) for part in media or ())
    return [{"role": "user", "content": content}]


# Our own lanes whose wire flattens, drops or does not map a video, audio or document part: the limit is
# ours, not evidence about a model. An OpenAI-compatible Chat route carries the part as given.
_OWN_LANES_WITHOUT_MEDIA = {"local": "local llama.cpp", "gigachat": "GigaChat",
                            "anthropic": "Anthropic Messages", "claudexor": "Claudexor"}


def own_lane_without_media(model: str, use_local: Any = None) -> str:
    """Our own lane that cannot carry a media part, named; "" when the route's wire carries it."""
    from ouroboros.provider_models import provider_for_model

    return _OWN_LANES_WITHOUT_MEDIA.get(provider_for_model(model, use_local=use_local), "")


def prepare_caption_image(block: dict, ctx: Any, llm: Any, usage: dict) -> tuple[str, str, str, str, str]:
    """``(model, url, digest, note, failure)``: each candidate is checked with its own pixels.

    A candidate whose known limits cannot carry the image is passed over; a failure
    for the chosen one is that block's caption failure, never the whole send's.
    """
    from ouroboros import vision_routing as vr

    def refused(model):
        try:
            prepared, _note = prepare_image_block_for_route(block, model)
        except (OSError, ValueError) as exc:
            return f"this image could not be prepared for the route's known limits: {exc}"
        check = vr.refusal_check(usage, [vr._image_digest(prepared)])
        return check(model) if check else ""

    model = vr.resolve_vision_caption_model(ctx, llm, use_local=bool(getattr(ctx, "use_local", False)),
                                            refused=refused)
    if not model:
        return "", "", "", "", ""
    try:
        prepared, note = prepare_image_block_for_route(block, model)
    except (OSError, ValueError) as exc:
        return "", "", "", "", f"image preparation failed: {exc}"
    url = vr._image_url_from_block(prepared)
    return model, url, vr._url_digest(url), note, ""
