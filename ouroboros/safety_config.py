"""Resolved Safety Supervisor settings authority and one-time upgrade persistence."""

import os
from typing import Any, Mapping, Optional, Sequence

OWNER_COVERAGE_KEY = "OUROBOROS_SAFETY_MODE"
OWN_LIFE_COVERAGE_KEY = "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"
SAFETY_RECHECK_MODEL_KEY = "OUROBOROS_MODEL_SAFETY_RECHECK"
SAFETY_RECHECK_ACCOUNT_KEY = "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT"
SAFETY_RECHECK_PROCESSING_KEY = "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING"
SAFETY_RECHECK_KEYS = (SAFETY_RECHECK_MODEL_KEY, SAFETY_RECHECK_ACCOUNT_KEY, SAFETY_RECHECK_PROCESSING_KEY)
SUPERVISOR_AXES = {OWNER_COVERAGE_KEY: "supervisor", OWN_LIFE_COVERAGE_KEY: "consciousness_supervisor"}


class SupervisorOwnerRefusal(PermissionError):
    """A write without the owner's authority would change the resolved Safety Supervisor: nothing was saved."""


def _safety_values(settings: dict) -> dict:
    from ouroboros.deployment_policy import effective_settings
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS
    from ouroboros.server_runtime import authored_model_slots, propose_unauthored_model_slots, apply_runtime_provider_defaults

    values = {**SETTINGS_DEFAULTS, **settings}
    propose_unauthored_model_slots(values, authored_model_slots(settings))
    return effective_settings(apply_runtime_provider_defaults(values)[0])


def safety_configuration(settings: dict) -> tuple:
    """Resolved checker identity; unrelated model/catalog changes remain ordinary writes. A deployment's
    checker is part of it (its fallbacks and no second check) and stays constant under any document."""
    return _resolved_safety_configuration(_safety_values(settings))


def _resolved_safety_configuration(values: dict) -> tuple:
    from ouroboros.settings_scales import normalize_safety_mode
    from ouroboros.model_slots import (model_role_option, normalize_model_role_options, safety_route,
                                      MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY)

    model, local = safety_route(read=values.get)

    def option(key):
        return model_role_option(key, "safety", settings=values, model=model, use_local=local)

    # Keep and protect the checker's own saved pin even while dormant. A local or API checker does not use
    # a subscription account: a pin on the Main or Light it follows is not a choice for this checker.
    account = option(MODEL_ACCOUNTS_KEY)
    if not account:
        saved_accounts, _ = normalize_model_role_options(MODEL_ACCOUNTS_KEY, values.get(MODEL_ACCOUNTS_KEY))
        account = saved_accounts.get("safety", "")
    options = (account, option(MODEL_CONTEXT_WINDOWS_KEY), option(MODEL_PROCESSING_PREFERENCES_KEY))
    recheck = _resolved_recheck_signature(values)
    return (model, local, options, recheck,
            normalize_safety_mode(values["OUROBOROS_SAFETY_MODE"]),
            normalize_safety_mode(values["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"]),
            str(values.get("OUROBOROS_SAFETY_OWNER_RULES") or ""))


def _resolved_recheck_signature(values: Mapping) -> tuple:
    """Stable signature of the resolved optional second checker for owner-write comparison, covering deployment policy,
    dedicated top-level Safety recheck keys, and any legacy subagent mark with its effective placement eligibility."""
    from ouroboros.configured_subagents import parse_configured_subagents
    from ouroboros.deployment_policy import checker
    from ouroboros.remote_placement import second_check_refusal

    if (managed := checker()) is not None:
        return ("deployment_policy", managed.routes())
    dedicated = tuple(str(values.get(key) or "").strip() for key in SAFETY_RECHECK_KEYS)
    legacy = ()
    if raw := values.get("OUROBOROS_SUBAGENTS"):
        try:
            catalog = parse_configured_subagents(raw)
            legacy = tuple((row.subagent_id, row.route, row.effort, row.processing_preference,
                            row.enabled, catalog.enabled, second_check_refusal(row, values))
                           for row in catalog.items if row.rechecks_flags)
        except ValueError:
            legacy = ("invalid", str(raw))
    return ("dedicated", dedicated, legacy) if any(dedicated) else legacy


def resolve_safety_second_check(settings: Optional[Mapping] = None, *, authored_keys: Optional[Sequence[str]] = None,
                                declined_ids: Any = (), reader: Any = None) -> dict:
    """One shared resolution of the optional blind second Safety reader (dedicated top-level keys first; absent an
    explicit dedicated choice, any legacy enabled ``rechecks_flags`` subagent row). Never mutates settings."""
    from ouroboros.configured_subagents import normalize_configured_subagents
    from ouroboros.deployment_policy import checker
    from ouroboros.loop_routes import route_identity
    from ouroboros.provider_models import claudexor_engine
    from ouroboros.remote_placement import second_check_refusal
    from ouroboros.settings_integrity import SettingsDocumentUnknown, runtime_catalog_settings
    from ouroboros.utils import sanitize_tool_result_for_log

    base = {"active": False, "source": "off", "model": "", "use_local": False,
            "account": "", "processing": "", "effort": "low", "row_id": "", "refusal": ""}
    if checker() is not None:
        return {**base, "source": "deployment_policy"}
    if settings is None:
        try:
            settings = (reader or runtime_catalog_settings)()
        except (ValueError, SettingsDocumentUnknown) as exc:
            return {**base, "source": "unreadable",
                    "refusal": f"its roster is unreadable: {sanitize_tool_result_for_log(str(exc))}"}
    dedicated_raw = str(settings.get(SAFETY_RECHECK_MODEL_KEY) or "").strip()
    dedicated_authored = (SAFETY_RECHECK_MODEL_KEY in authored_keys if authored_keys is not None else bool(dedicated_raw))
    if dedicated_raw:
        use_local = dedicated_raw.endswith(" (local)")
        model = dedicated_raw.removesuffix(" (local)") if use_local else dedicated_raw
        if not use_local and (remote := claudexor_engine(model)):
            return {**base, "source": "dedicated", "model": model,
                    "refusal": f"the second check names {remote}, and reads a flagged step only on this computer's engine or a key; nothing was sent"}
        if declined_ids and route_identity(model, use_local) in declined_ids:
            return {**base, "source": "dedicated", "model": model, "refusal": "its model declined this check earlier"}
        return {**base, "active": True, "source": "dedicated", "model": model, "use_local": use_local,
                "account": str(settings.get(SAFETY_RECHECK_ACCOUNT_KEY) or "").strip(),
                "processing": str(settings.get(SAFETY_RECHECK_PROCESSING_KEY) or "").strip(), "effort": "low"}
    if dedicated_authored:
        return base
    raw = settings.get("OUROBOROS_SUBAGENTS")
    if not raw:
        return base
    try:
        catalog, _ = normalize_configured_subagents(raw)
    except ValueError as exc:
        return {**base, "source": "unreadable",
                "refusal": f"its roster is unreadable: {sanitize_tool_result_for_log(str(exc))}"}
    row = next((r for r in catalog.items if r.rechecks_flags and r.enabled), None) if catalog.enabled else None
    if row is None:
        return base
    if refusal := second_check_refusal(row, settings):
        return {**base, "source": "legacy_subagent", "row_id": row.subagent_id, "refusal": refusal}
    target = str(row.route.target_id or "")
    use_local = target.endswith(" (local)")
    model = target.removesuffix(" (local)") if use_local else target
    if declined_ids and route_identity(model, use_local) in declined_ids:
        return {**base, "source": "legacy_subagent", "row_id": row.subagent_id,
                "refusal": "its model declined this check earlier"}
    return {**base, "active": True, "source": "legacy_subagent", "model": model, "use_local": use_local,
            "account": str(row.route.credential_profile_id or ""), "processing": str(row.processing_preference or ""),
            "effort": str(row.effort or "low"), "row_id": row.subagent_id}


def safety_configuration_requires_owner(previous: dict, settings: dict, *, before: dict | None = None,
                                        after: dict | None = None) -> bool:
    """Judge a prepared write, with unauthored slots absent from both documents.

    Only new provider proposals for still-unauthored slots may explain a changed
    checker. Keep every other checker input at its previous resolved value, so
    this exception never authorizes an explicit model, route, mark or rules edit.
    The gateway and the shared guard for inherited tiers supply effective
    snapshots to retain operator environment input; the documents still own
    whether a slot was authored. An unauthored slot the save
    leaves as it was read (an operator's variable) is effective state on both sides,
    never replaced by a proposal it did not take.
    """
    from ouroboros.server_runtime import provider_slot_proposals

    proposed = {**previous, **settings}
    values_after = _safety_values(proposed if after is None else after)
    resolved_after = _resolved_safety_configuration(values_after)
    expected = _safety_values(previous if before is None else before)
    if _resolved_safety_configuration(expected) == resolved_after:
        return False
    proposals = provider_slot_proposals(_proposal_input(previous, settings, proposed, before, after))
    taken = {}
    for key in ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT"):
        if key not in previous and key not in settings and expected[key] != values_after[key]:
            expected[key] = taken[key] = proposals[key]
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, retained_processing_pair
    if taken and retained_processing_pair(previous):  # a kept old tier fills a role such a proposal makes its own
        from ouroboros import config
        integrity = config._settings_integrity  # read as the saved routes' map is: with launch inputs, no mirror
        with integrity.settings_read_environ(integrity.skill_environ()):
            expected[tiers] = config.settings_of_document({**previous, **taken})[tiers]
    return _resolved_safety_configuration(expected) != resolved_after


def _proposal_input(previous: dict, settings: dict, proposed: dict, before: dict | None, after: dict | None) -> dict:
    """The access ``provider_slot_proposals`` derives sibling proposals from: defaults over the prepared write,
    with an UNAUTHORED Main taken at its effective value (the gateway's ``after``/``before`` snapshot carries an
    operator's environment Main the raw documents lack). Without it, removing a built-in key beside two named
    connections proposed Light's connection from a Main the save never changed — a disk-saved Main and the
    identical environment-supplied Main resolved differently. An authored Main keeps the write's own value, so
    this never explains an explicit checker edit."""
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    base = {**SETTINGS_DEFAULTS, **proposed}
    effective = after if after is not None else before
    if effective is not None and "OUROBOROS_MODEL" not in previous and "OUROBOROS_MODEL" not in settings:
        if "OUROBOROS_MODEL" in effective:
            base["OUROBOROS_MODEL"] = effective["OUROBOROS_MODEL"]
    return base


def _guard_safety_configuration(settings: dict, *, stored: dict | None, owner_write: bool = False,
                                unset: Sequence[str] = ()) -> None:
    from ouroboros import config as cfg
    rules = settings.get("OUROBOROS_SAFETY_OWNER_RULES", "")
    if not isinstance(rules, str) or len(rules.encode("utf-8")) > 64_000:
        raise ValueError("Safety owner rules must be text of at most 64,000 UTF-8 bytes")
    if owner_write or cfg.runtime_mode_at_least(cfg.get_runtime_mode(), "cyber_pro"):
        return
    # A copy: the retirement below must not take the old tier out of the pre-image the rooms' seed reads afterwards.
    previous = normalize_consciousness_safety(dict(stored or {}))
    from ouroboros.model_slots import (MODEL_ACCOUNTS_KEY as accounts, MODEL_CONTEXT_WINDOWS_KEY as windows,
                                       MODEL_PROCESSING_PREFERENCES_KEY as tiers,
                                       migrate_retired_processing_preference, retained_processing_pair)
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS
    from ouroboros.settings_launch_inputs import has_role_map_layer, without_unset
    integrity = cfg._settings_integrity
    environ = integrity.skill_environ()
    maps = {accounts, tiers, windows}
    if (retained_processing_pair(previous) or retained_processing_pair(settings) or maps.intersection(unset)
            or any(has_role_map_layer(document, key) for document in (previous, settings) for key in maps)
            or any(environ.get(key) and (key not in previous or key not in settings) for key in maps)):
        # An absent role map can inherit launch choices. Judge both sides with the same operator inputs
        # (not our mirrors) and omit explicit unsets from the document that would land.
        landed = without_unset(settings, unset)
        with integrity.settings_read_environ(environ):
            before = cfg.settings_of_document(stored, present=stored is not None)
            after = cfg.settings_of_document(landed)
            # Coverage is judged from the documents, as on the ordinary path: a level variable is no change of the
            # write, and the creating write's saved own-life Full is the install's level, whatever the variable says.
            # A saved level the write unsets is replaced by what the landed document reads (a launch variable or
            # the existing-document default), as ``supervisor_levels`` reports it for new work.
            removed = [key for key in SUPERVISOR_AXES if key in unset and key in (stored or {})]
            levels = supervisor_levels(normalize_consciousness_safety(landed), environ=environ) if removed else {}
            for key in SUPERVISOR_AXES:
                before[key] = previous.get(key, SETTINGS_DEFAULTS[key])
                after[key] = levels[key].get("next_task", before[key]) if key in removed else landed.get(key, before[key])
            refused = safety_configuration_requires_owner(previous, landed, before=before, after=after)
    else:
        settings = dict(settings)
        for document in (previous, settings):
            migrate_retired_processing_preference(document)
        refused = safety_configuration_requires_owner(previous, settings)
    if refused:
        raise SupervisorOwnerRefusal("The resolved Safety Supervisor is owner-controlled; use /api/owner/safety-model, safety-mode or safety-rules.")


def _own_life_seed(raw: dict) -> str:
    from ouroboros.settings_scales import normalize_safety_mode

    return normalize_safety_mode(raw.get(OWNER_COVERAGE_KEY, "full"))


def _own_life_upgrade_seed(raw: dict | None, *, pinned: bool) -> str | None:
    """The proposed value, before admission knows whether it can save the upgrade."""
    if raw is None or OWN_LIFE_COVERAGE_KEY in raw or pinned:
        return None
    return _own_life_seed(raw)


def normalize_consciousness_safety(raw: dict) -> dict:
    """Copy saved owner coverage into an absent consciousness field before defaults.

    Pure and idempotent: explicit choices, including full, never follow later edits.
    """
    if OWN_LIFE_COVERAGE_KEY in raw or OWNER_COVERAGE_KEY not in raw:
        return raw
    return {**raw, OWN_LIFE_COVERAGE_KEY: _own_life_seed(raw)}


def _migrate_consciousness_safety(raw: dict, *, lock_held: bool) -> dict:
    """Persist the upgrade once, on an existing document under its settings lock.

    An absent document is fresh; a pinned child snapshot is read-only. Neither
    is rewritten. Unlike raw reads, this upgrade also persists full when both fields
    are absent.
    """
    from ouroboros import config as cfg
    from ouroboros.settings_integrity import SETTINGS_INTEGRITY_ENV

    if not lock_held or (seed := _own_life_upgrade_seed(raw, pinned=bool(os.environ.get(SETTINGS_INTEGRITY_ENV)))) is None:
        return raw
    from ouroboros.utils import append_jsonl, utc_now_iso, write_text_atomic

    cfg._guard_live_settings_write()
    key = OWN_LIFE_COVERAGE_KEY
    migrated = {**raw, key: seed}
    try:
        with cfg._settings_integrity.settings_publication_boundary(cfg.DATA_DIR):
            write_text_atomic(cfg.SETTINGS_PATH, cfg.serialize_settings(migrated))
    except cfg._settings_integrity.SettingsPublicationRefused:
        # A proven unfinished Reset or an unproved profile: persist nothing and take no
        # post-save action (no event); the upgrade retries on the next locked load.
        return migrated
    append_jsonl(cfg.DATA_DIR / "logs" / "events.jsonl", {
        "type": "safety_settings_migration", "actor": "migration", "ts": utc_now_iso(),
        "key": key, "value": migrated[key],
    })
    return migrated


def get_safety_mode(kind: str = "owner") -> str:
    """Return captured Supervisor coverage (full | light | off).

    Ordinary modes use the owner writer; Cyber may configure subsequent work
    through the same settings owner. Coverage is separate from Cyber's advisory
    decision authority and from the facts of a saved physical request.

    The environment answers first (a saved level projected into it, or an operator's variable), inside a task the
    one the task captured. Without it, owner work reads the settings its task captured, and outside a task the
    saved level, else this install's default: ``light`` without a settings file, ``full`` once a file omits it. A
    task never reads the live file. My own life reads ``full`` without it. The deployment floor applies last.
    """
    from ouroboros import config as cfg
    from ouroboros.deployment_policy import effective_value
    from ouroboros.settings_integrity import _TASK_SETTINGS

    key = OWN_LIFE_COVERAGE_KEY if kind == "consciousness" else OWNER_COVERAGE_KEY
    snapshot = _TASK_SETTINGS.get()
    chosen = (os.environ if snapshot is None else snapshot.environ).get(key)  # saved (projected) or forwarded
    if not chosen and key == OWNER_COVERAGE_KEY:
        chosen = cfg._saved_or_default(key) if snapshot is None else snapshot.settings.get(key)
    return effective_value(key, cfg.normalize_safety_mode(chosen))


def supervisor_process_inputs() -> dict:
    """Read the live coverage inputs, without consulting any running task's snapshot."""
    from ouroboros.settings_integrity import SETTINGS_ENV_LOCK, SETTINGS_INTEGRITY_ENV

    with SETTINGS_ENV_LOCK:
        return {key: os.environ.get(key) for key in (*SUPERVISOR_AXES, SETTINGS_INTEGRITY_ENV)}


def supervisor_levels(raw: dict | None, *, environ: dict, unreadable: bool = False) -> dict:
    """New-work coverage facts from one document read. Reading does not publish an upgrade."""
    from ouroboros import config as cfg
    from ouroboros.deployment_policy import effective_value
    from ouroboros.settings_integrity import SETTINGS_INTEGRITY_ENV

    seed = _own_life_upgrade_seed(raw, pinned=bool(environ.get(SETTINGS_INTEGRITY_ENV)))
    absent = cfg.defaults_for_settings_document(raw is not None)  # what a silent file and environment read
    result = {}
    for key in SUPERVISOR_AXES:
        if effective_value(key, "off") == "full":
            result[key] = {"source": "deployment_policy", "next_task": "full"}
            continue
        if unreadable:
            result[key] = {"source": "unknown"}
            continue
        chosen, source = (raw or {}).get(key), "saved"
        if not cfg._disk_setting_present(chosen):
            chosen, source = environ.get(key), "environment"
        if str(chosen or "").strip().lower() not in cfg.VALID_SAFETY_MODES:
            source = "default"
        wanted = cfg.normalize_safety_mode(chosen or absent[key])
        level = effective_value(key, wanted)
        if key == OWN_LIFE_COVERAGE_KEY and seed is not None:
            upgraded = effective_value(key, seed)
            if upgraded != level:
                result[key] = {"source": "unknown", "after_legacy_upgrade": upgraded, "without_legacy_upgrade": level}
                continue
            source = "legacy"  # both paths agree; no own-life choice has been persisted yet
        result[key] = {"source": "deployment_policy" if level != wanted else source, "next_task": level}
    return result


def supervisor_settings_view(settings: dict, *, raw: dict | None, unreadable: bool, running: bool,
                             environ: dict | None = None) -> dict:
    """Show process and new-work facts separately from any running work's captured values."""
    from ouroboros.deployment_policy import effective_value
    from ouroboros.settings_scales import normalize_safety_mode

    if environ is None:
        environ = supervisor_process_inputs()
    choices = supervisor_levels(raw, environ=environ, unreadable=unreadable)
    result = {}
    for key, name in SUPERVISOR_AXES.items():
        choice = choices[key]
        now = effective_value(key, normalize_safety_mode(  # as ``get_safety_mode`` reads outside a task, on this read
            environ.get(key) or (settings.get(key) if key == OWNER_COVERAGE_KEY else None)))
        result[name] = {**choice, "effective": now, "current_process": now, "applies": "next_task",
                        "active_task_snapshot": running, "pending": running or choice.get("next_task", now) != now}
        if not unreadable:
            result[name]["configured"] = normalize_safety_mode(settings.get(key))
    return result


def coverage_kind(metadata) -> str:
    """Which coverage setting a call meets: work a linked Ouroboros's letter began (the host-stamped
    ``peer_letter`` of its root and helpers, ``gateway/peer_letters_api``) meets my own life's, like the work a
    place begins, though it stays ordinary queued work; everything else follows ``work_kind``."""
    from ouroboros.consciousness_authority import work_kind

    if isinstance(metadata, dict) and isinstance(metadata.get("peer_letter"), dict):
        return "consciousness"
    return work_kind(metadata)


OWNER_RULES_KEY = "OUROBOROS_SAFETY_OWNER_RULES"
_RULES_ADDRESS = "Settings › Your rules"


def owner_rules_section(*, session: bool = False) -> str:
    """The standing rules for an acting mind (``session``: a delegated session's start request): the owner's,
    then a managed deployment's organization rules under their own provenance (``organization_rules_section``).

    The owner's text is the Supervisor's own read (``runtime_setting``: this actor's settings snapshot), so a
    task's context and its checks hold the same bytes; a later save reaches the next task, turn or
    session start. Empty rules read as none; an unreadable setting is a gap, never none."""
    return _owner_rules(session) + organization_rules_section(session=session)


def organization_rules_section(*, session: bool = False) -> str:
    """The organization's rules from the deployment policy file, never presented as Settings words; ""
    outside a managed deployment or without rules, and a gap when the policy cannot be read."""
    from ouroboros.deployment_policy import organization_rules

    head = ("\n\nORGANIZATION RULES DELIVERY (host instructions, separate from canonical work order)\n" if session
            else "\n\n## My organization's rules\n\n")
    try:
        rules = organization_rules()
    except Exception as exc:
        return head + f"Unreadable now ({type(exc).__name__}): the deployment policy file holds them."
    if not rules.strip():
        return ""
    frame = (("The administrator of your host's deployment set these rules for Ouroboros and the work it delegates, "
              "this session included; verbatim from its policy file, not from Settings. The owner's rules cannot "
              "relax them; your assignment's explicit constraints also bind.") if session else
             ("Verbatim from this deployment's policy file, set by its administrator and not editable in Settings; "
              "every Safety check and delegated session reads them too. They bind beside my human's rules, which "
              "cannot relax them, nor can a place note. A changed file applies at the next start."))
    return head + frame + "\n\n" + rules


def _owner_rules(session: bool, *, settings: Optional[Mapping] = None) -> str:
    from ouroboros import config as cfg
    head = ("\n\nOWNER RULES DELIVERY (host instructions, separate from canonical work order)\n" if session
            else "## My human's standing rules\n\n")
    try:
        rules = str((settings.get(OWNER_RULES_KEY) if settings is not None else cfg.runtime_setting(OWNER_RULES_KEY, "")) or "")
    except Exception as exc:
        return head + f"Unreadable now ({type(exc).__name__}); they live in {_RULES_ADDRESS}."
    reach = ("every Safety check and delegated session reads them, while my marks reach only my own work and the "
             "sessions it starts")
    if not rules.strip():
        return head + f"None set: {_RULES_ADDRESS} is empty" + ("." if session else f"; once set, {reach}.")
    frame = (("The owner of your host set these standing rules for Ouroboros and the work it delegates, this "
              f"session included; verbatim from {_RULES_ADDRESS} as this start was prepared. Within their scope "
              "they outrank general defaults, as permission and as restriction; your assignment's explicit "
              "constraints also bind.") if session else
             (f"Verbatim from {_RULES_ADDRESS}, as this task's settings hold them; {reach}. Within their scope "
              "they bind in every mode (BIBLE P0) and outrank general defaults, as permission and as restriction; "
              "my human's notes in a place add rules for that place, and their words for a circle add rules for "
              "each place in it, permission only where they placed it. A change in Settings reaches the next task "
              "or turn."))
    return head + frame + "\n\n" + rules
