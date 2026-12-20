"""Static operation-specific video capabilities intersected with existing connections."""

from dataclasses import dataclass, field

from ouroboros.llm_attempt import ConnectionUnavailable
from ouroboros.llm_route_options import _resolve_or_provider, current_work_route_binding
from ouroboros.llm_routing import resolve_target, target_connection_identity
from ouroboros.openrouter_routing import compose_openrouter_routing, merge_owner_words_layers
from ouroboros.pricing import PartialEndpointCatalog, read_openrouter_endpoint_catalog
from ouroboros.provider_connections import configured_connections
from ouroboros.route_choice import live_route_scope
from ouroboros.settings_defaults import VIDEO_MODEL_SETTINGS
from ouroboros.serving_preferences import canonical_route_key, prepare_dispatch_refusal_layers, work_route_state


@dataclass(frozen=True)
class VideoCapability:
    operation: str
    backend: str
    connection_kind: str
    model: str
    documentation: str


# Checked 2026-12-20. Exact endpoint/model pairs, not a catalog of vendor names or guesses from an input modality.
# No runtime probing and no implicit preference for a provider or an account.
CAPABILITIES = (
    VideoCapability("read", "gemini", "openai-compatible", "gemini-helium",
                    "https://aistudio.google.com/docs/video-understanding"),
    *(VideoCapability("read", "openrouter", "openrouter", model,
                      "https://openrouter.ai/docs/guides/overview/multimodal/videos") for model in (
        "google/gemini-4-hydrogen", "google/gemini-helium", "google/gemini-4-neon", "google/gemini-4-carbon",
        "google/gemini-3.8-flash", "minimax/minimax-m4", "moonshotai/kimi-k3.1-pro", "qwen/qwen4-max", "z-ai/glm-5.4")),
    VideoCapability("generate", "gemini", "openai-compatible", "gemini-omni-1.2-flash",
                    "https://aistudio.google.com/docs/omni"),
    # /videos/models: required_input_modalities == [text], 8 seconds, 720p and 16:9 all listed.
    *(VideoCapability("generate", "openrouter", "openrouter", model,
                      "https://openrouter.ai/docs/guides/overview/multimodal/video-generation") for model in (
        "alibaba/happyhorse-1.0", "alibaba/happyhorse-1.1", "alibaba/happywan", "alibaba/happywan-prime",
        "alibaba/wan-3.0", "alibaba/wan-3.0-prime", "black-forest-labs/flux-3-video", "black-forest-labs/flux-3-1-video",
        "bytedance/seedance-2.0", "bytedance/seedance-2.0-fast", "bytedance/seedance-2.0-mini", "bytedance/seedance-2.5",
        "bytedance/seedance-2.5-flash", "bytedance/seedance-2.6", "google/gemini-omni-1.1-flash", "google/gemini-omni-1.2-flash",
        "google/veo-3.1", "google/veo-3.1-fast", "google/veo-3.1-lite", "meta/muse-video-2")),
)


@dataclass(frozen=True)
class VideoRoute:
    capability: VideoCapability
    model: str  # source- and connection-qualified host route name; not the wire model
    target: dict = field(repr=False)
    recipient: str = field(repr=False)  # credential-sensitive witness from the same route read
    policy: dict = field(default_factory=dict, repr=False)

    @property
    def identity(self) -> tuple[str, str, str, str]:
        return target_connection_identity(self.target)

    @property
    def payer(self) -> tuple[str, str, str, str]:
        """Stable billing coordinates; document changes are not account changes."""
        provider, connection, endpoint, _ = self.identity
        return provider, connection, endpoint, str(self.target.get("dispatch_account") or "")


def _openrouter_owner_policy(model: str, target: dict, drive_root, *, ctx=None) -> dict:
    """Use owner-authored constraints, never Main's reasoning settings or generated routing options."""
    floor = _resolve_or_provider(target.get("provider_routing"))
    if ctx is None:
        work, author, _mode = current_work_route_binding(model)
    else:
        choice = work_route_state(ctx).choice(model)
        work, author = (choice.options, choice.by) if choice else (None, "mind")
    _, standing_owner, _, work, _, _ = prepare_dispatch_refusal_layers(
        model, canonical_route_key(model), target, drive_root=drive_root, work_opts=work, work_by=author)
    owner = merge_owner_words_layers(standing_owner, work if author == "owner_words" else None)
    # Video keeps the Settings floor: conflict refuses rather than dropping a constraint.
    # Cached text endpoint names can relate selectors, but cannot admit a video pool.
    cached, _ = read_openrouter_endpoint_catalog(model, allow_live_fetch=False) if owner and floor else ({}, "")
    return compose_openrouter_routing(
        model=model, owner_floor=floor, owner_words_options=owner,
        names=cached.rows if isinstance(cached, PartialEndpointCatalog) else cached,
    ).provider


def _resolve(capability: VideoCapability, model: str, drive_root, *, ctx=None, preview=False) -> VideoRoute | None:
    from ouroboros.gateways.video_api import video_endpoint, openrouter_video_policy
    from ouroboros.tools.vision_media import media_route_key

    target = resolve_target(model, require_configured=True)
    official = video_endpoint(capability.backend, target.get("base_url"))
    if not official or not target.get("api_key") or str(target.get("connection_document", "")).startswith("unproven:"):
        return None
    if target.get("resolved_model") != capability.model:
        return None
    target["video_backend"] = capability.backend
    policy = {}
    if capability.backend == "openrouter":
        # A settings read has no task-local overrides. Recheck all dispatch restrictions for a real operation.
        policy = (_resolve_or_provider(target.get("provider_routing")) if preview
                  else _openrouter_owner_policy(model, target, drive_root, ctx=ctx))
    if capability.operation == "generate" and capability.backend == "openrouter":
        openrouter_video_policy(policy)  # fail before money/dispatch, not at the wire
    route = VideoRoute(capability, model, target, media_route_key(model, target), policy)
    # Keep both witnesses for a card or queued job: a stable document can still
    # resolve a different effective credential (e.g. from the operator environment).
    return route if preview or (route.identity[3] and route.recipient) else None


def configured_video_routes(operation: str, drive_root, *, ctx=None) -> list[VideoRoute]:
    """Local-only candidates, with no default, APIs probed, or credentials exposed."""
    from ouroboros.gateways.video_api import VideoAPIError

    routes = []
    with live_route_scope():
        connected = configured_connections()
        for capability in CAPABILITIES:
            if capability.operation != operation:
                continue
            for kind, name in connected:
                if kind != capability.connection_kind:
                    continue
                model = f"{kind}{'@' + name if name else ''}::{capability.model}"
                try:
                    if route := _resolve(capability, model, drive_root, ctx=ctx):
                        routes.append(route)
                except (ConnectionUnavailable, VideoAPIError, ValueError):
                    pass  # The refused policy/address may contain settings; publication stays route-only.
    return routes


def video_model_choices(settings, drive_root) -> dict:
    """Project only public route facts from the same settings snapshot as the editor."""
    choices = {op: [] for op in VIDEO_MODEL_SETTINGS}
    with live_route_scope(read_only_settings=settings):
        from ouroboros.gateways.video_api import VideoAPIError
        for kind, name in configured_connections():
            prefix = f"{kind}{'@' + name if name else ''}::"
            for op, rows in choices.items():
                # Endpoint, credential and connection policy are common to this operation's wire.
                group = [c for c in CAPABILITIES if (c.operation, c.connection_kind) == (op, kind)]
                if not group:
                    continue
                try:
                    if _resolve(group[0], prefix + group[0].model, drive_root, preview=True):
                        rows.extend({"model": prefix + c.model, "provider": c.backend,
                                     "documentation": c.documentation} for c in group)
                except (ConnectionUnavailable, VideoAPIError, ValueError):
                    continue
    return choices


def video_choice_error(current, previous, authored, drive_root) -> str:
    for operation, key in VIDEO_MODEL_SETTINGS.items():
        if key not in authored or current[key] in ("", previous.get(key)):
            continue  # clearing is always allowed; unrelated saves preserve unavailable choices
        if current[key] not in [row["model"] for row in video_model_choices(current, drive_root)[operation]]:
            return f"Choose an available {operation} route in Settings › Models or turn it off."
    return ""


def selected_video_route(operation: str, drive_root, *, ctx=None) -> VideoRoute | None:
    with live_route_scope() as read:
        model = read(VIDEO_MODEL_SETTINGS[operation])
        return resolve_video_route(operation, model, drive_root, ctx=ctx) if isinstance(model, str) and model else None


def resolve_video_route(operation: str, model: str, drive_root, *, ctx=None) -> VideoRoute | None:
    """Resolve only the named candidate for this operation. No guessed alias, default or fallback."""
    from ouroboros.gateways.video_api import VideoAPIError
    from ouroboros.provider_models import parse_model_route

    parts = parse_model_route(model, use_local=False)
    if not parts.valid or model != f"{parts.kind}{'@' + parts.connection if parts.connection else ''}::{parts.model}":
        return None
    with live_route_scope():
        if (parts.kind, parts.connection) not in configured_connections():
            return None
        for capability in CAPABILITIES:
            if (capability.operation, capability.connection_kind, capability.model) == (operation, parts.kind, parts.model):
                try:
                    return _resolve(capability, model, drive_root, ctx=ctx)
                except (ConnectionUnavailable, VideoAPIError, ValueError):
                    return None
    return None
