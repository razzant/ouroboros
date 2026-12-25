"""Helpers shared by server startup, onboarding, and WebSocket liveness."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Awaitable, Callable

from ouroboros.asgi_beat import ASGI_BEAT
from ouroboros.provider_models import DIRECT_PROVIDER_DEFAULTS, migrate_model_value
from ouroboros.config import SETTINGS_DEFAULTS, _parse_model_list
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

# The deep-review model key is a RETIRED setting (PR-3): the read seam migrates a
# stored value into a catalog row, so no provider default is applied to it here.
_MODEL_ROLE_SETTING_KEYS = {
    "main": "OUROBOROS_MODEL",
    "light": "OUROBOROS_MODEL_LIGHT",
    "fallback": "OUROBOROS_MODEL_FALLBACKS",
}
# Heavy is no longer an active role, but its bounded migration reader still
# needs to distinguish an owner's custom value from values Ouroboros itself
# shipped as Heavy/Code defaults (both spellings, every release that shipped
# one, plus each provider's current Heavy default), so an old default is not
# laundered into a new explicit API actor. This retired key is the only place
# equality with a former default still classifies a value: active model slots
# keep whatever was saved (``provider_slot_proposals`` fills only absent ones),
# and a model a provider really withdrew answers with that provider's own error.
# Source: release history, under regression tests; a catalog shows availability,
# never intent. If stale: an over-broad set clears an owner's choice.
_SHIPPED_LEGACY_HEAVY_DEFAULTS = frozenset({
    "google/gemini-" + "3.1-flash-lite", "google/gemini-3.5-flash",
    "anthropic/claude-opus-4.6", "anthropic::claude-opus-4-6",
    "anthropic/claude-opus-4.7", "anthropic::claude-opus-4-7",
    "anthropic/claude-opus-4.8", "anthropic::claude-opus-4-8",
    "openai/gpt-5.5", "openai::gpt-5.5", "openai::gpt-" + "5.4",
    "openai::gpt-5.6-sol", "anthropic::claude-opus-5", "gigachat::GigaChat-3-Ultra",
    *(
        str(provider_defaults.get("heavy", "") or "").strip()
        for provider_defaults in DIRECT_PROVIDER_DEFAULTS.values()
        if str(provider_defaults.get("heavy", "") or "").strip()
    ),
})
# The slots that take a provider proposal while nobody authored them.
MODEL_SLOT_KEYS = _ALL_MODEL_SLOT_KEYS = tuple(_MODEL_ROLE_SETTING_KEYS.values())
# The model roles whose saved value, blank included, beats an operator variable: those slots plus
# Vision and Consciousness, whose blank is the owner's "use Main" and which take no proposal.
SAVED_MODEL_ROLE_KEYS = (*MODEL_SLOT_KEYS, "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS")


def _truthy_setting(value) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes", "on"}


def _setting_text(settings: dict, key: str) -> str:
    return str(settings.get(key, "") or "").strip()


def _serialize_model_list(models: list[str]) -> str:
    return ",".join(model.strip() for model in models if str(model or "").strip())


def _exclusive_direct_remote_provider(settings: dict) -> str:
    """The one direct provider the settings reach, else '' (``provider_models.exclusive_direct_kind``)."""
    from ouroboros.provider_models import exclusive_direct_kind

    return exclusive_direct_kind(settings or {})


def has_remote_provider(settings: dict) -> bool:
    """Return configured access, independently of a source's momentary health."""
    from ouroboros.provider_models import parse_claudexor_model, provider_for_model

    main = str(settings.get("OUROBOROS_MODEL") or "")
    local = _truthy_setting(settings.get("USE_LOCAL_MAIN"))
    if provider_for_model(main, use_local=None if local else False) == "claudexor":  # a local Main still names its access
        try:
            parse_claudexor_model(main)
            return True
        except ValueError:
            pass
    from ouroboros.provider_models import any_api_connection_configured

    return any_api_connection_configured(settings)


def has_local_routing(settings: dict) -> bool:
    """Return True when a task-capable model slot is routed to local."""
    return any(
        _truthy_setting(settings.get(k))
        for k in ("USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "USE_LOCAL_FALLBACK")
    )


def needs_local_model_autostart(settings: dict) -> bool:
    """Return True when a configured root lane or API subagent needs local serving."""
    if any(
        _truthy_setting(settings.get(k))
        for k in (
            "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT",
            "USE_LOCAL_CONSCIOUSNESS", "USE_LOCAL_FALLBACK",
        )
    ):
        return True
    try:
        from ouroboros.configured_subagents import resolve_configured_subagents

        resolution = resolve_configured_subagents(settings)
        config = resolution.config
        return bool(
            config
            and config.enabled
            and any(
                row.enabled
                and row.route.kind == "api_model"
                and row.route.target_id.endswith(" (local)")
                for row in config.items
            )
        )
    except Exception:
        return False


def start_settings(reader) -> tuple[dict, str]:
    """The settings a start goes by, and why no work may begin on them (``""``: it may), from one read. What a person
    chose in a document that is there and cannot be read (access, budget, model, rules, sources of messages) is unknown,
    and no default is their choice: the defaults answered then only serve the pages. The reason names the cause and no
    path: ``/api/health`` tells it to anybody. The path is in the log."""
    from ouroboros import config
    from ouroboros.settings_integrity import SettingsDocumentUnknown, skill_settings

    for _ in range(2):  # a passing refusal (a scanner, a full table of open files) is asked once more
        try:
            return skill_settings(reader, strict=True), ""
        except SettingsDocumentUnknown as exc:
            cause = exc.__cause__ or exc
    without_a_copy = ""
    if isinstance(cause, OSError):  # the file may be whole: nobody is told to replace it
        why, help_with = cause.strerror or str(cause), "Make sure Ouroboros can read that file"
    elif not str(getattr(cause, "doc", "?")).strip("\0 \r\n\t"):  # what a power loss leaves
        why, help_with = "it is empty", "Restore a copy of it in the data folder"
        # the only way on for whoever has none; what goes with the file is said where they decide
        without_a_copy = (" Without a copy, delete the file and restart: your chats stay, your keys, limits and model are "
                          "to be set again, and if this server is open to the network, anybody can enter until a "
                          "password is set.")
    else:
        why, help_with = str(cause), "Repair it or restore a copy of it in the data folder"
    said = (f"Ouroboros could not read settings.json ({why}), so it did not start to work: your limits, model and rules belong "
            f"in that file. {help_with}, then restart Ouroboros.{without_a_copy}")
    log.error("%s (%s)", said, config.SETTINGS_PATH)
    return skill_settings(reader), said


def has_startup_ready_provider(settings: dict) -> bool:
    """Return True when the runtime has enough provider config to serve chat.

    Used both by startup/onboarding gating and by the supervisor-start gate.
    A local model source alone is not enough unless at least one lane is
    routed to that local runtime. (The packaged launcher imports this name —
    keep it stable.)
    """
    return has_remote_provider(settings) or has_local_routing(settings)


_LOCAL_LANE_FLAG_FOR_SLOT = {
    "OUROBOROS_MODEL_LIGHT": "USE_LOCAL_LIGHT",
    "OUROBOROS_MODEL_FALLBACKS": "USE_LOCAL_FALLBACK",
}


def authored_model_slots(document) -> set[str]:
    """The active model slots ``document`` carries as a choice: any saved value, blank included
    (blank Light follows Main, blank Fallbacks means no cross-model fallback, a blank Main runs
    as ``model_slots._main_model`` reads it). Only an absent slot takes a proposal."""
    return {key for key in _ALL_MODEL_SLOT_KEYS if key in document}


def subscription_slot_defaults(settings: dict) -> dict:
    """An unauthored Light and Fallbacks on a subscription Main (a Claudexor subscription, or a Kimi Code membership
    key, ``kimi_code``), new or updated install alike: Light stays blank and follows Main, Fallbacks stay empty (the
    local runtime when its Fallback box is ticked), so a key added for another purpose never becomes a role's paid
    route. A saved slot, blank included, keeps its value.

    Main is read on its own lane, as its send resolves it: one that runs local (USE_LOCAL_MAIN) keeps the other
    proposals.
    """
    from ouroboros.kimi_code import PROFILE
    from ouroboros.model_slots import local_lane_label
    from ouroboros.provider_connections import model_connection_profile
    from ouroboros.provider_models import parse_claudexor_model, parse_model_route

    main = _setting_text(settings, "OUROBOROS_MODEL")
    route = parse_model_route(main, use_local=_truthy_setting(settings.get("USE_LOCAL_MAIN")))
    if not route.valid:
        return {}
    if route.kind == "claudexor":
        try:
            parse_claudexor_model(main)
        except ValueError:
            return {}
    elif route.kind != "openai-compatible" or model_connection_profile(main, settings, use_local=route.local) != PROFILE:
        return {}
    fallback = local_lane_label(main, True) if _truthy_setting(settings.get("USE_LOCAL_FALLBACK")) else ""
    return {"OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": fallback}


def provider_slot_proposals(settings: dict, *, by_key_only: bool = False) -> dict:
    """What an UNAUTHORED Main/Light/Fallbacks slot takes, from the configured access.

    On a subscription Main, Light and Fallbacks take ``subscription_slot_defaults`` instead (``by_key_only``: what the
    access alone proposes, as releases before that rule ran it: ``upgrade_notices.subscription_roles_notice``).
    One exclusive direct provider: its own defaults. Several direct providers or a compatible
    endpoint with no OpenRouter serving, or a local-only install: blank Light (it follows
    Main) and blank Fallbacks (no cross-model chain until chosen) — matching the setup
    contract's ``direct-multi``, ``openai-compatible`` and ``local`` profiles — except a lane
    routed local while Main is not, whose shipped id is then a route the install runs (for
    Fallbacks the only chain entry). The same blanks, whatever the access, while Main names a
    named row that is gone (``_main_row_gone``: its removal recruits no other key) or runs local
    under an id that names none of several named keys. Otherwise the shipped defaults. Each proposal
    names its kind's ``proposal_connection`` (the built-in key first, else the only named one).
    Several named ones and no built-in: the key the owner's Main names; before that choice the shipped
    spelling, which no key here runs, while Settings asks for it (``main_connection_choice``).
    A proposal never replaces a saved value (DEVELOPMENT: Provider Independence).
    """
    from ouroboros.provider_connections import direct_provider_defaults
    from ouroboros.provider_models import (
        any_api_connection_configured, configured_kinds, direct_only_kinds, route_on_connection)

    provider, kind, name = _proposal_connection(settings)
    def on_connection(value: str) -> str:  # Fallbacks is a chain: each entry on the connection
        return _serialize_model_list([route_on_connection(model, kind, name or "") for model in _parse_model_list(value)])

    subscription = {} if by_key_only else subscription_slot_defaults(settings)
    local_main, off = _truthy_setting(settings.get("USE_LOCAL_MAIN")), {}
    if _main_row_gone(settings) or (name is None and local_main):  # Main names no key the two could follow
        off = _network_lanes_off(settings, local_main=local_main)
    if provider:  # its connection's own profile: an OpenAI one on Responses proposes that profile
        defaults = direct_provider_defaults(provider, settings, name)
        return {key: on_connection(defaults[role]) for role, key in _MODEL_ROLE_SETTING_KEYS.items() if role in defaults} | off | subscription
    proposals = {key: on_connection(_setting_text(SETTINGS_DEFAULTS, key)) for key in _ALL_MODEL_SLOT_KEYS}
    # Under a local Main the subscription its unused text still names is no access for Light: only a key is.
    remote = (any_api_connection_configured if local_main else has_remote_provider)(settings)
    local_only = not remote and bool(_setting_text(settings, "LOCAL_MODEL_SOURCE"))
    kinds = configured_kinds(settings)  # the shipped Light and Fallbacks are OpenRouter ids: none serves, they reach no key
    unrouted = "openrouter" not in kinds and ("openai-compatible" in kinds or len(direct_only_kinds(settings, kinds=kinds)) > 1)
    if local_only or unrouted:
        proposals.update(_network_lanes_off(settings, local_main=local_main))
    return proposals | off | subscription


def _network_lanes_off(settings: dict, *, local_main: bool) -> dict:
    """Blank Light (it follows Main) and Fallbacks (no chain), except a lane ticked local while Main is not."""
    return {key: "" for key, flag in _LOCAL_LANE_FLAG_FOR_SLOT.items()
            if local_main or not _truthy_setting(settings.get(flag))}


def _main_row_gone(settings: dict) -> bool:
    """Whether Main, read on its own lane, names a named API row ``settings`` no longer has (Remove). A row
    turned off is still there; a built-in, local or Claudexor Main names no row."""
    from ouroboros.provider_connections import find_row, settings_view
    from ouroboros.provider_models import PROVIDER_KINDS, parse_model_route

    route = parse_model_route(_setting_text(settings, "OUROBOROS_MODEL"),
                              use_local=_truthy_setting(settings.get("USE_LOCAL_MAIN")))
    return (route.valid and bool(route.connection) and route.kind in PROVIDER_KINDS
            and find_row(settings_view(settings)[1], route.kind, route.connection) is None)


def _proposal_connection(settings) -> tuple[str, str, str | None]:
    """``(exclusive direct provider or '', the kind proposals use, its proposal_connection)``; where
    several named connections leave that None, the serving one Main's route names, if any."""
    from ouroboros.provider_connections import configured_connections
    from ouroboros.provider_models import parse_model_route, proposal_connection

    provider = _exclusive_direct_remote_provider(settings)
    kind = provider or "openrouter"
    name = proposal_connection(kind, settings)
    main = parse_model_route(_setting_text(settings, "OUROBOROS_MODEL"),
                             use_local=None if _truthy_setting(settings.get("USE_LOCAL_MAIN")) else False)
    if name is None and main.valid and main.kind == kind and (kind, main.connection) in configured_connections(settings):
        name = main.connection  # the owner's Main chose the key; its Light and Fallbacks follow it
    return provider, kind, name


def main_connection_choice(settings: dict, document) -> list[str]:
    """The connections (``openai@work``, in owner order) Settings asks the owner to choose Main's
    among: Main is unauthored (``document`` and no operator variable set it) and several named
    connections of the proposal's kind serve, no built-in one (#2969). [] in every other case."""
    from ouroboros.provider_connections import configured_connections
    from ouroboros.provider_models import connection_id
    from ouroboros.settings_integrity import operator_variables

    if "OUROBOROS_MODEL" in (document or {}) or operator_variables(os.environ, ("OUROBOROS_MODEL",)):
        return []
    _provider, kind, name = _proposal_connection(settings)
    return [] if name is not None else [
        connection_id(kind, named) for served, named in configured_connections(settings) if served == kind]


def propose_unauthored_model_slots(settings: dict, authored) -> dict:
    """Apply the provider proposals in place only to slots outside ``authored`` (saved blanks count). An unauthored
    Main takes its proposal first and its siblings follow that Main, not an earlier projection (a replaced row's name)."""
    proposals = provider_slot_proposals(settings)
    if "OUROBOROS_MODEL" not in authored and _setting_text(settings, "OUROBOROS_MODEL") != proposals["OUROBOROS_MODEL"]:
        settings["OUROBOROS_MODEL"] = proposals["OUROBOROS_MODEL"]
        proposals = provider_slot_proposals(settings)
    settings.update({key: proposals[key] for key in _ALL_MODEL_SLOT_KEYS if key not in authored})
    return settings


def local_fallback_only(document, settings: dict) -> dict:
    """``{Fallbacks: "<Main> (local)"}`` while the owner's choice of the local runtime alone stands: ``document`` holds
    it (``settings_scales.LOCAL_FALLBACK_ONLY_KEY``) beside its saved blank chain and the Fallback box is ticked in
    ``settings``; else ``{}``. The blank stays the document's chain, so an older reader reads no chain there, clearing
    the box brings that blank back (an operator's variable it kept off stays off), and a blank saved without the choice
    keeps meaning no chain. An absent chain needs no such reading: its proposal follows the box."""
    from ouroboros.model_slots import local_lane_label
    from ouroboros.settings_scales import LOCAL_FALLBACK_ONLY_KEY

    chain, document = "OUROBOROS_MODEL_FALLBACKS", document or {}
    if not (_truthy_setting(document.get(LOCAL_FALLBACK_ONLY_KEY)) and chain in document
            and not _setting_text(document, chain) and _truthy_setting(settings.get("USE_LOCAL_FALLBACK"))):
        return {}
    return {chain: local_lane_label(_setting_text(settings, "OUROBOROS_MODEL"), True)}


def repropose_unedited_slots(settings: dict, document, written, shown) -> set[str]:
    """The Settings save's rule: the ``unedited_unauthored_slots`` are re-proposed in ``settings``
    for the access the save now carries (Vision/Consciousness take none), and returned so the caller
    does not persist them. One an operator's variable sets (``settings_integrity.operator_variables``)
    keeps that value, as the next read takes it: in this process, its children and the next task."""
    from ouroboros.settings_integrity import operator_variables

    unauthored = unedited_unauthored_slots(document, written, shown)
    operator = operator_variables(os.environ, unauthored)
    propose_unauthored_model_slots(settings, set(_ALL_MODEL_SLOT_KEYS) - (unauthored - set(operator)))
    settings.update(operator)
    return unauthored


def unedited_unauthored_slots(document, written, shown) -> set[str]:
    """The ``SAVED_MODEL_ROLE_KEYS`` a write leaves unauthored: absent from the ``document`` on disk and
    either not ``written`` or written exactly as the writer read them (``shown``; for the Settings save, what
    GET showed, respelled onto the exclusive provider: an operator's ``openai/x`` reads ``openai::x``).
    The Settings save posts every model role, so posting a proposal back unchanged is not a choice; the key
    stays absent and keeps following the configured access (an owner's partial write: ``gateway.owner_authorship``)."""
    return {key for key in SAVED_MODEL_ROLE_KEYS if key not in document
            and (key not in written or str(written[key]) == str(shown.get(key)))}


def settings_read_catalog(settings: dict):
    """The subagent catalog a Settings read of the loaded ``settings`` shows: the one in force, else the
    unsaved candidate offered in its place (``resolve_settings_subagent_candidate``), else ``None``."""
    from ouroboros.configured_subagents import (
        SUBAGENTS_SETTING,
        configured_subagents_dict,
        resolve_settings_subagent_candidate,
    )

    shown = settings.get(SUBAGENTS_SETTING)
    if shown in (None, ""):
        config = resolve_settings_subagent_candidate(apply_runtime_provider_defaults(dict(settings))[0])[0].config
        shown = configured_subagents_dict(config) if config is not None else None
    return shown


def repropose_unedited_catalog(settings: dict, document, written, shown) -> set[str]:
    """The Settings save's rule for the subagent catalog (owner decision: an Agents edit or onboarding completion
    authors one, an unrelated save does not). A never-configured ``document`` (``review_pool_migration.
    migration_trigger``) authors none: the read shows its factory rows, an operator's environment catalog or the
    unsaved candidate. A write leaving that catalog as ``shown`` (not ``written``, or equal once canonical: Settings
    posts the loaded catalog with every save) keeps it unauthored; ``settings`` then carries what the next read
    takes for the access the write carries. Returns the key the caller does not persist."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING, canonical_subagents
    from ouroboros.review_pool_migration import TRIGGER_NEVER_CONFIGURED, apply_at_read_seam, migration_trigger
    from ouroboros.settings_integrity import operator_variables

    posted = written.get(SUBAGENTS_SETTING)
    if migration_trigger(document) != TRIGGER_NEVER_CONFIGURED or (
            posted not in (None, "") and canonical_subagents(posted) != canonical_subagents(settings_read_catalog(shown))):
        return set()
    if automatic_catalog(document):  # our own projection is no operator catalog: the factory rows follow the access
        settings[SUBAGENTS_SETTING] = ""
        apply_at_read_seam(settings, merged=True)
    else:  # an operator's catalog keeps standing in, byte for byte
        settings.update(operator_variables(os.environ, (SUBAGENTS_SETTING,)))
    return {SUBAGENTS_SETTING}


def automatic_catalog(document) -> bool:
    """Whether the catalog a read shows for ``document`` is the read's own, following Main and access (Settings →
    Agents says Automatic): the document authors none (never-configured) and no operator's variable stands in."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from ouroboros.review_pool_migration import TRIGGER_NEVER_CONFIGURED, migration_trigger
    from ouroboros.settings_integrity import operator_variables

    return (migration_trigger(document) == TRIGGER_NEVER_CONFIGURED
            and not operator_variables(os.environ, (SUBAGENTS_SETTING,)))


def _clear_shipped_legacy_heavy(settings: dict) -> list[str]:
    """Remove only old product-authored Heavy defaults before actor migration.

    ``USE_LOCAL_HEAVY`` is explicit saved owner intent, so it wins even while
    the local source is temporarily unavailable.  Arbitrary Heavy values also
    survive verbatim; only the values ``_SHIPPED_LEGACY_HEAVY_DEFAULTS`` names
    are removed.
    """
    current = _setting_text(settings, "OUROBOROS_MODEL_HEAVY")
    if not current or _truthy_setting(settings.get("USE_LOCAL_HEAVY")):
        return []
    if current not in _SHIPPED_LEGACY_HEAVY_DEFAULTS:
        return []
    settings["OUROBOROS_MODEL_HEAVY"] = ""
    return ["OUROBOROS_MODEL_HEAVY"]


def apply_runtime_provider_defaults(settings: dict) -> tuple[dict, bool, list[str]]:
    """Every route consumer's normalization of a loaded mapping; it never replaces a model value.

    The retired Heavy key's shipped defaults are cleared, and with exactly one direct
    provider whose built-in key serves a saved id is respelled onto that provider's prefix
    (``migrate_model_value``: the same model, ``openai/x`` -> ``openai::x``), each entry of the
    Fallbacks chain on its own: its place owns an account pin and a tier, so order and repeats
    stay, and a chain its box runs on this computer holds no route to respell. A provider reached
    only through named connections names no key such a respelling could pay with, so its saved
    ids stay as written. Unauthored slots already hold their
    ``provider_slot_proposals`` (the loader); a saved value — blank, former default or a
    route without access — stays as written, honestly unavailable when unreachable."""
    from ouroboros.provider_models import proposal_connection

    normalized = dict(settings)
    changed_keys = _clear_shipped_legacy_heavy(normalized)
    provider = _exclusive_direct_remote_provider(normalized)
    if provider and proposal_connection(provider, normalized) == "":
        for key in _ALL_MODEL_SLOT_KEYS:
            if key == "OUROBOROS_MODEL_FALLBACKS" and _truthy_setting(normalized.get("USE_LOCAL_FALLBACK")):
                continue
            saved = _parse_model_list(_setting_text(normalized, key))
            spelled = [migrate_model_value(provider, model) for model in saved]
            if spelled != saved:
                normalized[key] = _serialize_model_list(spelled)
                changed_keys.append(key)
    return normalized, bool(changed_keys), changed_keys


def setup_remote_if_configured(settings: dict, log) -> None:
    """Restore a saved code-copy choice; a token alone is for GitHub tools."""
    slug = str(settings.get("GITHUB_REPO") or "").strip()
    token = settings.get("GITHUB_TOKEN", "")
    if not slug or not token:
        return
    from supervisor.git_ops import configure_personal_remote

    remote_ok, remote_msg, _resolved = configure_personal_remote(slug, token)
    if not remote_ok:
        log.warning("Remote configuration failed on startup: %s", remote_msg)


# The browser's liveness frame; a client reconnects after about three silent beats (CLIENT_CONTRACT §5).
WS_HEARTBEAT_INTERVAL_SEC = 15.0


async def ws_heartbeat_loop(
    has_clients_fn: Callable[[], bool],
    broadcast_fn: Callable[[dict], Awaitable[None]],
    interval_sec: float = WS_HEARTBEAT_INTERVAL_SEC,
    on_beat: Callable[[float], None] | None = None,
) -> None:
    """Keep embedded clients active and give watchdogs a steady liveness signal.

    Every beat also stamps the ASGI loop's own beat (``asgi_beat.ASGI_BEAT``: when it came, how much later than
    ``interval_sec``) and hands that lateness to ``on_beat``; the stamp ends with this coroutine."""
    token = ASGI_BEAT.start(interval_sec)
    try:
        while True:
            slept_since = time.monotonic()
            await asyncio.sleep(interval_sec)
            late = ASGI_BEAT.beat(slept_since)
            if on_beat is not None:
                on_beat(late)
            if not has_clients_fn():
                continue
            await broadcast_fn({
                "type": "heartbeat",
                "ts": utc_now_iso(),
            })
    finally:
        ASGI_BEAT.stop(token)


def start_ws_heartbeat(
    loop: asyncio.AbstractEventLoop,
    bind_broadcast_loop: Callable[[asyncio.AbstractEventLoop], None],
    has_clients_fn: Callable[[], bool],
    broadcast_fn: Callable[[dict], Awaitable[None]],
) -> asyncio.Task[None]:
    """Bind thread-side broadcasts before starting this generation's heartbeat, whose lateness every open
    socket keeps for its disconnect line (``gateway.ws.note_loop_lateness``)."""
    from ouroboros.gateway.ws import note_loop_lateness

    bind_broadcast_loop(loop)
    return asyncio.create_task(ws_heartbeat_loop(has_clients_fn, broadcast_fn, on_beat=note_loop_lateness),
                               name="ws-heartbeat")
