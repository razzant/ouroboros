"""Which keys one partial owner settings write authors (``owner_settings._owner_update_settings``).

An owner decision changes the keys it decides; every other value stays in force. The writer hands a transform the
settings the loader reads in place (``in_force``: the document, then the operator's environment, then the shipped
default, with proposals and the deployment policy), so it decides from what the owner saw, and lands on the
document as saved (``saved_document``):

- each key it changed from that view, and each its caller names as an explicit choice (a wait card's role, the
  context pair, the desktop consent), which lands even when it equals the value in force;
- every other key the document holds, in its saved spelling;
- a key it only carried, solely where leaving it out would move the value in force: the two task bounds and the
  new install's Safety coverage of owner work in a document it creates (``settings_scales.OPTIONAL_BOUND_LEGACY``,
  ``EXISTING_DOCUMENT_DEFAULTS``) unless the environment sets them, the consciousness coverage a saved foreground
  Safety choice would seed (``safety_config``). Never a proposal (an unauthored model slot, the never-configured
  catalog): it follows the configured access a write may change.

The effort format marker is saved only with the effort keys it describes (``settings_scales.normalize_effort_document``).
Receipts compare the same in-place reads before and after the commit. A whole document (Settings, onboarding) is
written as handed over and takes no part of this rule.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional


def in_force(document: Optional[Mapping[str, Any]], *, present: bool = True,
             environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """What the loader reads for ``document`` once the values this tree mirrored into the environment no longer stand
    in for a key it leaves unset (``settings_integrity.skill_environ``, or the one ``environ`` a write took); an
    operator's own variable still does. A flag reads as its reader does (``config._settings_flag_enabled``): a stored
    value first, then the environment's, in any spelling (JSON ``false``, ``0``, ``off``, blank: off)."""
    from ouroboros import config, deployment_policy
    from ouroboros.settings_integrity import settings_read_environ, skill_environ

    environ = dict(skill_environ() if environ is None else environ)
    with settings_read_environ(environ):
        view = config.settings_of_document(document, present=present)
    for key in config.FLAG_SETTING_KEYS:
        raw = document.get(key) if isinstance(document, Mapping) else None
        if (raw := environ.get(key) if raw is None else raw) is not None:
            view[key] = deployment_policy.effective_value(key, "true" if config.flag_value(raw) else "false")
    for key, read in (("OUROBOROS_CONTEXT_MODE", config.normalize_context_mode),
                      ("OUROBOROS_SAFETY_MODE", config.normalize_safety_mode),
                      ("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", config.normalize_safety_mode)):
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
    saved = {key: raw[key] if key in raw and config.coerce_settings_raw({key: raw[key]})[key] == value else value
             for key, value in document.items() if key not in seam}
    saved.update((key, raw[key]) for key in seam if key in raw)
    return saved


def changed_keys(proposed: Mapping[str, Any], view: Mapping[str, Any]) -> set:
    """The keys ``proposed`` sets apart from ``view``, judged over the settings' own types."""
    from ouroboros import config

    put, shown = config.coerce_settings_raw(dict(proposed)), config.coerce_settings_raw(dict(view))
    return {key for key in put if key not in shown or put[key] != shown[key]}


def landed_document(proposed: Mapping[str, Any], *, view: Mapping[str, Any], saved: Mapping[str, Any],
                    decided: Iterable[str], environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """``proposed`` reduced to what the write authors: each ``decided`` key as proposed, each saved key as saved, and a
    carried key only where its absence would move the value in force (``view``), a proposal never (``config``'s
    ``propose_unauthored_model_slots`` and read seam). A key ``proposed`` drops is gone."""
    from ouroboros.review_pool_migration import environment_overridable_keys
    from ouroboros.server_runtime import MODEL_SLOT_KEYS
    from ouroboros.settings_scales import EFFORT_FORMAT_KEY, EFFORT_RANGE_KEYS, LOCAL_GPU_FORMAT_KEY, LOCAL_GPU_KEY

    decided = set(decided)
    landed = {key: value if key in decided else saved[key]
              for key, value in proposed.items() if key in decided or key in saved}
    for keys, marker in ((set(EFFORT_RANGE_KEYS), EFFORT_FORMAT_KEY), ({LOCAL_GPU_KEY}, LOCAL_GPU_FORMAT_KEY)):
        if decided & keys and marker in proposed:  # a decided value lands with the format it is written in
            landed[marker] = proposed[marker]
    after, follows = in_force(landed, environ=environ), {*MODEL_SLOT_KEYS, *environment_overridable_keys(landed)}
    landed.update({key: value for key, value in proposed.items()
                   if key not in landed and key not in follows and after.get(key) != view.get(key)})
    return landed


__all__ = ["changed_keys", "in_force", "landed_document", "saved_document"]
