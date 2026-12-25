"""Which keys one partial owner settings write authors (``owner_settings._owner_update_settings``).

An owner decision changes the keys it decides; every other value stays in force. The writer hands a transform the
settings the loader reads in place (``in_force``: the document, then the operator's environment, then the shipped
default, with proposals and the deployment policy), so it decides from what the owner saw, and lands on the
document as saved (``saved_document``):

- each key it changed from that view, and each its caller names as an explicit choice (a wait card's role, the
  context pair, the desktop consent), which lands even when it equals the value in force;
- other saved keys in their saved spelling, except for legacy effort bounds whose effective value needs preserving
- a key it only carried, solely where leaving it out would move the value in force: the two task bounds and the
  new install's Safety coverage of owner work in a document it creates (``settings_scales.OPTIONAL_BOUND_LEGACY``,
  ``EXISTING_DOCUMENT_DEFAULTS``) unless the environment sets them, the consciousness coverage a saved foreground
  Safety choice would seed (``safety_config``). Never a proposal (an unauthored model slot, the never-configured
  catalog): it follows the configured access a write may change.

A format marker (the effort range's, the GPU layers', each optional cap's) is saved only with a decided key it
describes, so a 10, 3, 6 or 14400 the owner chooses stays a choice (``settings_scales.unchosen_saved_document``).
Receipts compare the same in-place reads before and after the commit. A Settings save lands by this rule, the keys
it names being its decisions (``owner_settings.DecidedSettings``). Setup decides its own form; a deliberately
written whole document (e.g. the Colab document) is written as handed over and takes no part of it.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional

from ouroboros.provider_models import MINIMAX_DEFAULT_REGION, ZAI_DEFAULT_PLAN
from ouroboros.remote_placement import LOCAL, NEW_SESSIONS_KEY
from ouroboros.settings_defaults import EXPLICIT_BLANK_KEYS, explicit_blank_choices, store_explicit_blanks


# Only these editable blank choices already have a nonempty spelling with the same meaning. A whole-document
# read/write keeps old blanks (which inherit launch input); an ordinary Save authors the explicit meaning instead.
EXPLICIT_EMPTY_CHOICES = {"MINIMAX_REGION": MINIMAX_DEFAULT_REGION, "ZAI_PLAN": ZAI_DEFAULT_PLAN, NEW_SESSIONS_KEY: LOCAL,
                          "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS": "auto"}


def mark_scalar_inverses(changes: dict, before: Mapping, written: dict, *, present: bool, environ: Mapping) -> None:
    """Distinguish persisted history from what a client's Undo should write."""
    from ouroboros.config import FLAG_SETTING_KEYS
    from ouroboros.settings_scales import OPTIONAL_BOUND_LEGACY

    legacy = (EXPLICIT_EMPTY_CHOICES.keys() | EXPLICIT_BLANK_KEYS) - explicit_blank_choices(before)
    for key in legacy & changes.keys():
        if before.get(key) == "":  # an old blank has the same launch semantics as omission
            changes[key]["undo_unset"] = True
    for key in changes.keys() & FLAG_SETTING_KEYS:
        if key in before and before[key] is None:
            changes[key]["undo_unset"] = True  # inherited; do not pin the former launch value
    if not present and (bounds := OPTIONAL_BOUND_LEGACY.keys() & changes.keys()):
        after_unset = in_force({key: value for key, value in written.items() if key not in bounds}, environ=environ)
        for key in bounds:
            if after_unset[key] != changes[key]["old"]:
                changes[key]["undo_unset"] = False  # file now exists; merely unsetting would select the legacy cap


def in_force(document: Optional[Mapping[str, Any]], *, present: bool = True,
             environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """What the loader reads for ``document`` once the values this tree mirrored into the environment no longer stand
    in for a key it leaves unset (``settings_integrity.skill_environ``, or the one ``environ`` a write took); an
    operator's own variable still does."""
    from ouroboros import config, deployment_policy
    from ouroboros.settings_integrity import settings_read_environ, skill_environ

    environ = dict(skill_environ() if environ is None else environ)
    with settings_read_environ(environ):
        view = config.settings_of_document(document, present=present)
    for key, read in (("OUROBOROS_CONTEXT_MODE", config.normalize_context_mode),
                      ("OUROBOROS_SAFETY_MODE", config.normalize_safety_mode)):
        if (not isinstance(document, Mapping) or key not in document) and environ.get(key):
            view[key] = deployment_policy.effective_value(key, read(environ[key]))
    return view


def saved_document(raw: Mapping[str, Any], document: Mapping[str, Any]) -> Dict[str, Any]:
    """``document`` (the read's normalized keys) as saved: a value the read only re-typed keeps its exact saved form (a
    saved ``false`` stays ``false`` where the default is text) and a migrated or derived one stays as the read
    translates it. A read-seam default for an absent key (``review_pool_migration.environment_overridable_keys``: the
    factory reviewers minted for an old document) keeps only the raw value, so the environment it yields to still
    wins."""
    from ouroboros import config
    from ouroboros.review_pool_migration import environment_overridable_keys

    seam = environment_overridable_keys(raw)
    typed = config.coerce_settings_raw(raw, clamp_wake_bounds=False)
    saved = {key: raw[key] if key in typed and typed[key] == value else value
             for key, value in document.items() if key not in seam}
    saved.update((key, raw[key]) for key in seam if key in raw)
    return saved


def changed_keys(proposed: Mapping[str, Any], view: Mapping[str, Any]) -> set:
    """The keys ``proposed`` sets apart from ``view``, judged over the settings' own types."""
    from ouroboros import config

    put, shown = config.coerce_settings_raw(dict(proposed)), config.coerce_settings_raw(dict(view))
    return {key for key in put if key not in shown or put[key] != shown[key]}


def role_map_request(role: Any, fields: Mapping, condition: Any, *, fallback: bool) -> str:
    """Validate the scoped Models request; whole-map writes do not name a role."""
    from ouroboros.gateway.owner_settings import SettingsChangedElsewhere
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS, MODEL_ROLE_SETTINGS, model_role_local_key

    if (not isinstance(role, str) or role not in MODEL_ROLE_SETTINGS or (role == "fallback") != fallback
            or role == "websearch"):
        raise ValueError("Role options must name the role edited through this endpoint.")
    route, local = MODEL_ROLE_SETTINGS[role], model_role_local_key(role)
    maps = fields.keys() & set(MODEL_ROLE_OPTION_KEYS)
    guards = ({route, local} - {""}) | (set(MODEL_ROLE_OPTION_KEYS) if fallback else maps)
    companions = {route, local} - {""}
    if fallback:
        from ouroboros.settings_scales import LOCAL_FALLBACK_ONLY_KEY

        companions.add(LOCAL_FALLBACK_ONLY_KEY)
    if not maps or fields.keys() - maps - companions:
        raise ValueError("Send only the edited role's option maps and route fields.")
    if any(not isinstance(fields[key], dict) or fields[key].keys() != {role} or fields[key][role] is None for key in maps):
        raise ValueError("An option map must contain only the edited role, with an explicit value.")
    if not isinstance(condition, dict) or any(not condition.get(key) for key in guards):
        raise SettingsChangedElsewhere("Reload Settings before saving the role and its options.")
    return role


def role_maps_in_force(view: Mapping, fields: dict, role: str) -> dict:
    """An effective candidate for existing validation, never the authored map written to disk."""
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS
    from ouroboros.settings_launch_inputs import merge_role_map

    return {key: merge_role_map(key, view.get(key), value) if key in MODEL_ROLE_OPTION_KEYS and role else value
            for key, value in fields.items()}


def check_fallback_options(current: Mapping, shown: Mapping, authored: set[str]) -> None:
    """Check new positional options against the resulting chain, after proposals and local-only choice resolution."""
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS, MODEL_ROLE_SETTINGS, _parse_model_list, normalize_model_role_options

    keys = authored.intersection(MODEL_ROLE_OPTION_KEYS)
    if not keys:
        return
    count = len(_parse_model_list(current[MODEL_ROLE_SETTINGS["fallback"]]))
    for key in keys:
        proposed = normalize_model_role_options(key, current[key])[0].get("fallback", [])
        if not any(proposed[count:]):
            continue  # removing an option is fine
        previous = normalize_model_role_options(key, shown[key])[0].get("fallback", [])
        # A carried legacy or launch entry is not a new option.
        if any(value and (index >= len(previous) or value != previous[index])
               for index, value in enumerate(proposed[count:], count)):
            raise ValueError("A fallback option has no model in the resulting list. Choose a fallback model before saving its options.")


def check_role_map_sources(role: str, before: dict, after: dict, conditions: Mapping) -> None:
    """A scoped option also stands on the route it follows; the writer already compared the supplied tokens."""
    from ouroboros.gateway.owner_settings import SettingsChangedElsewhere
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS, _follow_chain, model_role_local_key

    for family in set(_follow_chain(role, settings=before) + _follow_chain(role, settings=after)) - {role}:
        keys = {MODEL_ROLE_SETTINGS[family], model_role_local_key(family)} - {""}
        if keys - conditions.keys():
            raise SettingsChangedElsewhere("Reload Settings before saving options on a route this role follows.")


def saved_role_entries(raw: Mapping, shown: Mapping) -> dict[str, list[str]]:
    """Advertise scoped saves and prove authorship without exposing unserved option values."""
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS, normalize_model_role_options

    entries = {}
    for key in raw.keys() & set(MODEL_ROLE_OPTION_KEYS):
        effective = normalize_model_role_options(key, shown[key])[0]
        entries[key] = [role for role, value in normalize_model_role_options(key, raw[key])[0].items()
                        if effective.get(role) == value]
    return entries


def landed_document(proposed: Mapping[str, Any], *, view: Mapping[str, Any], saved: Mapping[str, Any],
                    decided: Iterable[str], environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Store the decided changes and keep other saved values, converting legacy effort bounds as needed.
    Carry a value only if omission would change the effective setting in ``view``. Never store a generated
    proposal (``config.propose_unauthored_model_slots`` and the read seam). A key ``proposed`` drops is gone."""
    from ouroboros import settings_scales as scales
    from ouroboros.review_pool_migration import environment_overridable_keys
    from ouroboros.server_runtime import MODEL_SLOT_KEYS

    decided = set(decided)
    landed = {key: value if key in decided else saved[key]
              for key, value in proposed.items() if key in decided or key in saved}
    for keys, marker in ((set(scales.EFFORT_RANGE_KEYS), scales.EFFORT_FORMAT_KEY),
                         ({scales.LOCAL_GPU_KEY}, scales.LOCAL_GPU_FORMAT_KEY),
                         ({scales.OWNER_CAP_KEY}, scales.OWNER_CAP_FORMAT_KEY),
                         ({scales.MODEL_CAP_KEY}, scales.MODEL_CAP_FORMAT_KEY),
                         ({scales.SUBAGENT_CAP_KEY}, scales.SUBAGENT_CAP_FORMAT_KEY),
                         ({scales.WAKE_MAX_KEY}, scales.WAKE_MAX_FORMAT_KEY)):
        if decided & keys and marker in proposed:  # a decided value lands with the format it is written in
            landed[marker] = proposed[marker]
    after, follows = in_force(landed, environ=environ), {*MODEL_SLOT_KEYS, *environment_overridable_keys(landed)}
    # The first independent effort edit also converts legacy bounds that used to widen around Main.
    # Carry only a bound whose effective value would move, leaving ordinary inheritance alone.
    if saved.get(scales.EFFORT_FORMAT_KEY) != 1 and landed.get(scales.EFFORT_FORMAT_KEY) == 1:
        floor, _, ceiling = scales.EFFORT_RANGE_KEYS
        for key in (floor, ceiling):
            if key in landed and key not in decided and after.get(key) != view.get(key):
                landed[key] = view[key]
    landed.update({key: value for key, value in proposed.items()
                   if key not in landed and key not in follows and after.get(key) != view.get(key)})
    # Compare the saved marker and the keys this partial write actually chose, never the blank in a merged view.
    blanks = (explicit_blank_choices(landed) - decided) | {
        key for key in decided & EXPLICIT_BLANK_KEYS if landed.get(key) == ""}
    store_explicit_blanks(landed, blanks)
    return landed


__all__ = ["changed_keys", "in_force", "landed_document", "saved_document"]
