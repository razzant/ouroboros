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

import re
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


class _ReceiptChanges(dict):
    """Committed setting changes carrying verified old -> new connection revisions for the public HTTP receipt."""

    def __init__(self, changes: Mapping[str, Any], connection_revisions: dict[str, dict[str, str]]) -> None:
        super().__init__(changes)
        self.connection_revisions = connection_revisions


def receipt_companions(changes: Mapping[str, Any]) -> dict[str, Any]:
    """Project optional public-receipt companions (warnings, connection_revisions) without touching audit rows."""
    out: dict[str, Any] = {}
    if hasattr(changes, "warnings"):
        out["warnings"] = list(changes.warnings)
    if revisions := getattr(changes, "connection_revisions", None):
        out["connection_revisions"] = dict(revisions)
    return out


def receipt_connection_revisions(changes: dict, before_doc: dict, after_doc: dict,
                                 before_view: dict, after_view: dict,
                                 connection_plan: Mapping[str, Any]) -> dict:
    """Attach verified old -> new connection revisions after publish_connection_revisions succeeds."""
    if not changes:
        return changes
    from ouroboros.gateway.owner_settings import connection_revision

    before_revs = connection_plan.get("before") or {}
    after_revs = connection_plan.get("after") or {}
    moved: dict[str, dict[str, str]] = {}
    for name in sorted(set(before_revs) | set(after_revs)):
        if not name:
            continue
        old_rev = connection_revision(before_doc, name, effective=before_view, revisions=before_revs)
        new_rev = connection_revision(after_doc, name, effective=after_view, revisions=after_revs)
        if old_rev != new_rev:
            moved[name] = {"old": old_rev, "new": new_rev}
    return _ReceiptChanges(changes, moved) if moved else changes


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

    if (not isinstance(role, str) or role not in MODEL_ROLE_SETTINGS
            or (role in ("fallback", "websearch")) != fallback):
        raise ValueError("Role options must name the role edited through this endpoint.")
    route, local = MODEL_ROLE_SETTINGS[role], model_role_local_key(role)
    maps = fields.keys() & set(MODEL_ROLE_OPTION_KEYS)
    guards = ({route, local} - {""}) | (set(MODEL_ROLE_OPTION_KEYS) if role == "fallback" else maps)
    companions = {route, local} - {""}
    if role == "websearch":
        from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY

        guards.add("OUROBOROS_WEBSEARCH_BACKEND")
        companions.clear()
        if maps != {MODEL_PROCESSING_PREFERENCES_KEY}:
            raise ValueError("Web search has only a processing tier.")
    elif role == "fallback":
        from ouroboros.settings_scales import LOCAL_FALLBACK_ONLY_KEY

        companions.add(LOCAL_FALLBACK_ONLY_KEY)
    if not maps or fields.keys() - maps - companions:
        raise ValueError("Send only the edited role's option maps and route fields.")
    if any(not isinstance(fields[key], dict) or fields[key].keys() != {role} or fields[key][role] is None for key in maps):
        raise ValueError("An option map must contain only the edited role, with an explicit value.")
    if not isinstance(condition, dict) or any(not condition.get(key) for key in guards):
        raise SettingsChangedElsewhere("Reload Settings before saving the role and its options.")
    return role


def role_fast_request(choice: Any, role: str, fields: Mapping) -> tuple[str, ...]:
    """A scoped map may accompany a model edit. Only the tier control names a Fast choice."""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY

    if (not isinstance(choice, str) or not role or (choice.partition(":")[0] if role == "fallback" else choice) != role
            or (role != "safety_recheck" and MODEL_PROCESSING_PREFERENCES_KEY not in fields)):
        raise ValueError("Name the row whose Fast tier you selected.")
    return (choice,)


_BIND_ID = re.compile(r"[0-9a-f]{32}")


def fast_bind_error(body: Any) -> str:
    """Inspect the whole envelope before any writer consumes its own control fields."""
    if not isinstance(body, dict) or "fast_bind_id" not in body:
        return ""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers

    ident = body["fast_bind_id"]
    if not isinstance(ident, str) or not _BIND_ID.fullmatch(ident):
        return "Use a fresh 32-character lowercase hex fast_bind_id."
    if "agent_fast" in body:
        from ouroboros.configured_subagents import SUBAGENTS_SETTING as roster
        from ouroboros.remote_placement import stored_places

        field = "settings" if "settings" in body else roster
        if (body.keys() != {field, "agent_fast", "fast_bind_id", "if_unchanged"}
                or (field == "settings" and (not isinstance(body[field], dict) or body[field].keys() != {roster}))
                or not isinstance(body["if_unchanged"], dict) or body["if_unchanged"].keys() != {roster}
                or stored_places(body.get("settings", body))):
            return "Confirm one saved Fast agent with just its unchanged roster and read token."
        return ""
    field = tiers if body.get("role_options") == "fallback" else "settings"
    if (body.keys() != {field, "role_options", "role_fast", "fast_bind_id", "if_unchanged"}
            or (field == "settings" and (not isinstance(body[field], dict) or body[field].keys() != {tiers}))):
        return "Confirm one saved Fast row with only its tier map and read conditions."
    return ""


def plan_agent_fast(raw: dict, view: dict, prepared: dict, plan: dict, condition: dict, decided: set,
                    agent: str, bind_id: str, owner_write: bool) -> None:
    """Only a saved local subscription may receive a restoration marker."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING as roster, parse_configured_subagents
    from ouroboros.gateway.owner_effort import named_connection
    from ouroboros.gateway.owner_settings import SettingsChangedElsewhere
    from ouroboros.remote_placement import AGENT_FAST, agent_catalog_view, agent_payment_route, bind_agent_fast
    from ouroboros.provider_models import payment_source

    if roster not in decided or not condition.get(roster):
        raise SettingsChangedElsewhere("Reload the agent before choosing Fast.")
    if bind_id:
        def catalog(settings):
            return parse_configured_subagents(agent_catalog_view(settings).get(roster))

        proofs = raw.get(AGENT_FAST, {})
        saved = catalog(raw) if raw.get(roster) else None
        row = saved and next((r for r in saved.items if r.subagent_id == agent), None)
        if (not row or row.processing_preference != "fast" or not isinstance(proofs, dict) or agent in proofs
                or saved != catalog(view) or saved != catalog(prepared)
                or any(payment_source(*agent_payment_route(row, doc))[:2] != ("claudexor", "") for doc in (raw, view, prepared))):
            raise SettingsChangedElsewhere("Confirm only an unchanged, unconfirmed Fast agent on its saved subscription.")
        # Avoid normalizing unrelated rows when only pairing this one with its source.
        prepared[roster] = raw[roster]
    bind_agent_fast(prepared, agent, plan, confirmed_connection=named_connection(condition),
                    owner_write=owner_write, bind_id=bind_id, effective=view)


def agent_fast_bind_ids(raw: Mapping, shown: Mapping, status: dict) -> dict[str, str]:
    """A private choice id never leaves the writer. Expose only active operator confirmations."""
    from ouroboros.model_slots import FAST_BIND_PREFIX
    from ouroboros.remote_placement import agent_fast_choices

    saved, visible = agent_fast_choices(raw), agent_fast_choices(shown)
    ids = {}
    for key, proof in saved.items():
        if status.get(key) != "active" or proof != visible.get(key):
            continue
        nonce = proof.get("choice_id")
        if isinstance(nonce, str) and nonce.startswith(FAST_BIND_PREFIX):
            ident = nonce[len(FAST_BIND_PREFIX):]
            if _BIND_ID.fullmatch(ident):
                ids[key] = ident
    return ids


def _check_fast_bind(role: str, prior: dict, raw: dict, before: dict, prepared: dict, after: dict,
                     condition: dict) -> None:
    """The writer already compared the supplied tokens. Prove the complete address and its saved author here."""
    from ouroboros.gateway.owner_settings import SettingsChangedElsewhere
    from ouroboros.model_slots import (
        MODEL_ROLE_OPTION_KEYS, MODEL_ROLE_SETTINGS, PROCESSING_PREFERENCE_KEY,
        fast_bind_target, fast_roles, model_role_local_key, normalize_model_role_options,
    )

    family = role.partition(":")[0]
    keys = {MODEL_ROLE_SETTINGS[family], model_role_local_key(family), *MODEL_ROLE_OPTION_KEYS} - {""}
    target = fast_bind_target(role, raw)
    if (role in prior or not target or PROCESSING_PREFERENCE_KEY in raw or role not in fast_roles(raw)
            or keys - condition.keys() or condition.keys() & {"connection", "connection_edit", "ultrafast"}
            or any(fast_bind_target(role, view) != target for view in (before, prepared, after))):
        raise SettingsChangedElsewhere("Confirm only an unchanged, unconfirmed Fast row on its saved subscription.")
    for old, new in ((raw, prepared), (before, after)):
        for key in MODEL_ROLE_OPTION_KEYS:
            if normalize_model_role_options(key, old.get(key))[0] != normalize_model_role_options(key, new.get(key))[0]:
                raise SettingsChangedElsewhere("Keep the saved model options unchanged when confirming Fast.")


def role_fast_bind_ids(raw: Mapping, shown: dict, proofs: dict, withheld: list[str]) -> dict[str, str]:
    """Only live, saved confirmations from the same read that supplies the tier token."""
    from ouroboros.model_slots import FAST_BIND_PREFIX, fast_bind_target, fast_roles

    if not proofs:
        return {}
    ids = {}
    for role in (proofs.keys() & fast_roles(raw) & fast_roles(shown)) - set(withheld):
        nonce = proofs[role][0]
        if not nonce.startswith(FAST_BIND_PREFIX):
            continue
        ident = nonce[len(FAST_BIND_PREFIX):]
        target = fast_bind_target(role, raw)
        if target and target == fast_bind_target(role, shown) and _BIND_ID.fullmatch(ident):
            ids[role] = ident
    return ids


def fallback_order(body: dict) -> list[int] | None:
    """New position -> old position. A new row has no prior choice to carry."""
    from ouroboros.gateway.owner_settings import SettingsChangedElsewhere
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS

    if "fallback_from" not in body:
        return None
    order = body.pop("fallback_from")
    key = "OUROBOROS_MODEL_FALLBACKS"
    if (not isinstance(order, list) or any(type(i) is not int or i < -1 for i in order)
            or len(set(order) - {-1}) != len(order) - order.count(-1) or key not in body):
        raise ValueError("Send each previous fallback position once and -1 for each addition.")
    guards = body.get("if_unchanged")
    if not isinstance(guards, dict) or not all(guards.get(k) for k in (key, "USE_LOCAL_FALLBACK", *MODEL_ROLE_OPTION_KEYS)):
        raise SettingsChangedElsewhere("Reload Settings before moving fallback models.")
    return order


def plan_role_fast(prior: dict, raw: dict, view: dict, prepared: dict, environ: Mapping, revisions: dict, *,
                   choices: tuple, order: list | None, scoped_fallback: bool, condition: dict | None,
                   fast_bind_id: str = "") -> tuple[dict, set[str]]:
    """Carry witnessed choices under the settings lock. A new choice requires both the row and its payer."""
    from uuid import uuid4
    from ouroboros.gateway.owner_effort import named_connection
    from ouroboros.gateway.owner_settings import SettingsChangedElsewhere, _fallback_connections
    from ouroboros.model_slots import (FAST_BIND_PREFIX, MODEL_PROCESSING_PREFERENCES_KEY as tiers, _configured_option_route,
                                       _parse_model_list, carried_role_fast, fast_roles, launch_fast_roles, ProfileUltrafast)
    from ouroboros.provider_connections import api_connection_for_model, fast_payer
    from ouroboros.safety_config import SAFETY_RECHECK_PROCESSING_KEY as second
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    launch = launch_fast_roles(raw, environ) if any(environ.get(k) and prepared.get(k) for k in (tiers, second)) else set()
    confirm_ultrafast = "ultrafast" in (condition or {})  # checked by check_main_ultrafast under this lock
    if not (prior or launch or choices or order is not None or scoped_fallback or confirm_ultrafast):
        return {}, set()
    after = apply_runtime_provider_defaults(in_force(prepared, environ=environ))[0]
    active = fast_roles(after)
    stored = active & fast_roles(prepared)
    if set(choices) - stored:
        raise ValueError("Send the selected Fast tier with its row.")
    before = apply_runtime_provider_defaults(view)[0]
    if fast_bind_id:
        _check_fast_bind(choices[0], prior, raw, before, prepared, after, condition or {})
    if scoped_fallback or order is not None:
        key = "OUROBOROS_MODEL_FALLBACKS"
        old, new = _parse_model_list(before[key]), _parse_model_list(after[key])
        if scoped_fallback:
            fast = [model for i, model in enumerate(new) if f"fallback:{i}" in active]
            if _fallback_connections(after, fast) - _fallback_connections(before, old) - {named_connection(condition)}:
                raise SettingsChangedElsewhere("Check the new fallback connection before choosing Fast.")
        if order is not None:
            # Editing one model in place keeps all addresses. A move cannot also rename its source.
            edit = order == list(range(len(old))) and sum(a != b for a, b in zip(old, new)) == 1
            if len(order) != len(new) or (not edit and any(
                    i != -1 and (i >= len(old) or old[i] != model) for i, model in zip(order, new))):
                raise ValueError("Fallback positions must describe the resulting model list.")
    kept = carried_role_fast(prior, stored.difference(choices), before, after, revisions,
                             previous=raw, written=prepared, environ=environ, order=order, launch=launch)
    if (confirm_ultrafast and not launch_fast_roles(prepared, environ, tier="ultrafast")
            and (proof := ProfileUltrafast.proof(after, revisions=revisions, document=prepared, environ=environ))):
        kept["main"] = proof
    for role in choices:
        place = _configured_option_route(role, after)
        payer = fast_payer(place, revisions=revisions, settings=after, document=prepared, environ=environ)
        name = api_connection_for_model(*place)
        if not payer or (name and name != named_connection(condition)):
            raise SettingsChangedElsewhere("Check this row's connection before choosing Fast.")
        nonce = FAST_BIND_PREFIX + fast_bind_id if fast_bind_id else f"choice:{uuid4().hex}"
        kept[role] = [nonce, *payer]
    changed = {second if role == "safety_recheck" else tiers
               for role in prior.keys() | kept.keys() if prior.get(role) != kept.get(role)}
    return kept, changed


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
