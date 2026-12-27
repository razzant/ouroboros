"""The owner-scoped settings WRITE seam — one lock, one commit boundary.

Every owner endpoint that persists SETTINGS goes through here: the generic
``POST /api/settings``, the single-decision owner endpoints (runtime mode,
auto-grant, context mode, the Safety model, levels and rules, desktop keep-running, a trusted engine's silent period),
a model-wait card's saved choice, and the atomic ``POST /api/onboarding/complete``. Membership is defined by calling
``_owner_update_settings`` — directly with a transform, or through
``_owner_write_settings`` with a whole document — not by wearing the decorator:
the capability-evidence acknowledgement writes its own route-fingerprinted
ledger and never touches settings.json, so it is NOT one of these and holds no
settings lock. Incidental writers outside those endpoints (the launcher's confirmed
decisions, the agent's ``set_tool_timeout``) pass ``fields_on_saved_document``: their
named fields land and nothing else, so they author no runtime mode they did not name. An endpoint's
transform reads the settings in force and lands what it changed or names; a value it merely carried lands only
where its absence would move it (``owner_authorship``: a first document's task bounds outrank later env ones). Four
invariants live in this module because each of them was previously
re-implemented (or silently skipped) per call site:

1. **The lock is a precondition, not a hint.** ``_acquire_settings_lock``
   returns ``None`` when it times out; writing anyway made "atomic" a claim the
   code did not keep. A failed acquisition now aborts BEFORE any precondition
   or write, with a typed ``SettingsLockUnavailable``.
2. **A precondition is proved under that lock**, against the state the write is
   about to overwrite — not against a read taken before a multi-second daemon
   call. A refusal aborts with ``SettingsPreconditionFailed`` and writes
   nothing.
3. **The commit boundary is visible.** Once ``write_text_atomic`` returns, the
   bytes ARE on disk; a failure in a LATER step (env projection, supervisor
   start, hot-reload side effects) must be reported as its own fact, never as
   "nothing was saved" (BIBLE P1). ``CommitBoundary`` carries that distinction
   from the writer to the response.
4. **``saved`` is a field on BOTH sides of that boundary.** Once a post-commit
   failure started answering ``saved=true``, an error envelope that merely omits
   the field became unreadable — the client cannot tell "nothing was written"
   from an old or truncated response. ``unsaved_error`` is the one pre-commit
   refusal shape, and it always carries ``saved=false``.
5. **The writer's receipt is the settings history.** ``_owner_update_settings``
   returns the before → after of every key its commit changed, taken under its
   own lock; the generic save, the Safety owner endpoints and a model-wait card's
   saved choice record exactly that (``record_settings_change``), so no endpoint
   keeps a key list of its own. The other writers keep no such record.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import math
import pathlib
import re
import secrets
import threading
from typing import Any, Callable, Dict, Iterable, Optional, Sequence

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.config import defaults_for_settings_document as _defaults_for_settings_document
from ouroboros.context_mode_compat import normalize_context_mode_compat
from ouroboros.control_actor import PAUSE_AUTHORS
from ouroboros.gateway._helpers import json_error, request_drive_root
from ouroboros.gateway.owner_authorship import changed_keys, in_force, landed_document, mark_scalar_inverses, saved_document
from ouroboros.redaction import saved_key_values
from ouroboros.safety_config import SUPERVISOR_AXES
from ouroboros.settings_integrity import (
    SettingsDocumentUnknown, SettingsIntegrityError, read_settings_json_strict, read_settings_json_verified,
)
from ouroboros.settings_scales import monthly_sum
from ouroboros.settings_setup_contract import (
    BUDGET_SETTING_KEYS, BUDGET_TIMEZONE_KEY, MONTHLY_BUDGET_FACTS, MONTHLY_BUDGET_KEY, MONTHLY_BUDGET_RAISED_AT_KEY,
    MONTHLY_BUDGET_SINCE_KEY, parse_budget_setting, parse_monthly_budget,
)
from ouroboros.utils import append_jsonl, utc_now_iso, write_text_atomic

log = logging.getLogger(__name__)

# The context mode and its one-window false provenance tombstone are authored together by
# the owner endpoint, never by a generic save (see prepare_settings_for_persist).
_CONTEXT_MODE_KEYS = ("OUROBOROS_CONTEXT_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW")


# In-PROCESS serialization for every read-merge-write on the settings document.
# The FILE lock inside ``_owner_update_settings`` serializes only the WRITES: a
# writer that reads the document, merges (possibly for a long time, off the
# event loop), then writes, would silently revert a single-decision endpoint
# that landed in between. Every event-loop writer used to inherit this
# serialization for free from the loop itself; a threaded writer does not.
# A read-fingerprint ``precondition`` (the onboarding transaction) refuses
# THIS writer's own stale merge, but cannot stop a lock-holding writer whose
# read predated this write from landing afterwards — so the onboarding
# transaction holds this lock TOO, from its write through its environment
# projection and hot-reload effects, symmetric with the generic save.
_settings_document_lock = threading.Lock()


class SettingsDocumentBusy(TimeoutError):
    """The in-process settings-document lock was not acquired within its bound.

    A writer wedged inside its hot-reload side effects would otherwise hold
    every later writer forever — the onboarding save among them ("Saving..."
    with nothing ever written). Typed so the endpoints answer it honestly.

    The bound refuses the waiting writer; it never interrupts the holder, which
    keeps the lock until its body ends.
    """


@contextlib.contextmanager
def settings_document_mutation():
    """Hold the in-process document lock across one read-merge-write (bounded)."""
    from ouroboros.config import get_settings_document_lock_timeout_sec

    timeout_sec = get_settings_document_lock_timeout_sec()
    if not _settings_document_lock.acquire(timeout=timeout_sec):
        raise SettingsDocumentBusy(
            f"another settings write is still in progress after {timeout_sec}s; "
            "nothing was written — try again"
        )
    try:
        yield
    finally:
        _settings_document_lock.release()


class SettingsPreconditionFailed(RuntimeError):
    """A locked-in precondition refused the write; nothing was persisted."""


class BindingRefused(ValueError):
    """The proposed Main tier has no matching confirmed destination."""


class SettingsChangedElsewhere(SettingsPreconditionFailed):
    """A per-key condition no longer describes the stored value."""


class SettingsUndoUnavailable(SettingsChangedElsewhere):
    """The saved value may still match, but this process cannot prove its inverse."""


class SettingsDocumentUnreadable(SettingsPreconditionFailed, SettingsDocumentUnknown):
    """The settings document exists but does not read as a JSON object (an open the OS refuses, broken
    JSON, another JSON type). Only an absent document is new: this one is never merged into or written
    over as if it were empty, and its bytes stay exactly as they are. The owner endpoints' form of the
    one strict read's ``SettingsDocumentUnknown`` (``settings_integrity.read_settings_json_strict``)."""


UNREADABLE_SETTINGS_REFUSAL = (
    "Ouroboros could not read settings.json, so nothing was saved: saving would overwrite what it holds. Repair the file or "
    "restore a copy of it, then try again. Do not move or delete it: the keys and the network password are in it."
)


class SettingsLockUnavailable(RuntimeError):
    """The settings lock could not be taken; nothing was checked or persisted."""


# The typed code of a write the deployment policy refused (``deployment_policy.DeploymentPolicyRefusal``).
MANAGED_BY_DEPLOYMENT = "managed_by_deployment"


class CommitBoundary:
    """Where "saved" starts being true.

    ``committed`` flips the moment the settings bytes land on disk. Everything
    after that is a POST-commit step, named in ``stage`` so a failure can say
    WHICH step failed instead of implying the save itself did."""

    def __init__(self) -> None:
        self.committed = False
        self.stage = ""
        self.receipt: dict = {"receipt": "unavailable"}

    def commit(self) -> None:
        self.committed = True
        self.stage = ""

    def at(self, stage: str) -> None:
        self.stage = str(stage or "")


def unsaved_error(message: str, status: int = 400, **extra: Any) -> JSONResponse:
    """A settings write that failed BEFORE the commit. Nothing is on disk.

    The counterpart of ``post_commit_failure_response``, and it exists for the
    same reason: ``saved`` has to be a FIELD on both sides of the boundary. Once
    a post-commit failure started answering ``saved=true``, an envelope that
    merely omits ``saved`` became ambiguous — a client cannot tell "nothing was
    written" from an older or truncated response. Every pre-commit refusal on an
    owner settings-write surface goes through here."""
    return json_error(message, status, saved=False, **extra)


def post_commit_failure_response(exc: BaseException, boundary: CommitBoundary) -> JSONResponse:
    """The settings ARE saved and a later step failed. Say both, in that order."""
    stage = boundary.stage or "post-save"
    log.error("Settings saved, but the %s step failed afterwards", stage, exc_info=True)
    # Built directly rather than through ``json_error``, whose second parameter
    # IS named ``status`` — the envelope's own ``status`` field is a different
    # thing and must reach the body.
    return JSONResponse(
        {
            "error": (f"Settings were saved to disk, but the {stage} step failed "
                      f"afterwards: {type(exc).__name__}: {exc}"),
            "status": "saved_with_post_commit_error",
            "saved": True,
            "post_commit_failed": stage,
            **boundary.receipt,
        },
        status_code=500,
    )


def settings_write_refusal(exc: Exception) -> JSONResponse | None:
    """The same typed pre-commit refusals on generic and dedicated owner writers."""
    from ouroboros.deployment_policy import PACKAGED_BODY, DeploymentPolicyRefusal, PackagedInstallationRefusal
    from ouroboros.remote_recipients import RecipientPreview, RecipientsUnconfirmed
    from ouroboros.settings_integrity import SettingsPublicationRefused

    if isinstance(exc, SettingsPublicationRefused):
        # The physical publication boundary refused before any byte landed. A proven
        # unfinished Reset keeps the exact typed refusal the boot witness already returns;
        # every other cause reports its own non-save reason, never a pretended Reset.
        if exc.cause == "reset_interrupted":
            return unsaved_error(str(exc), 409, code="reset_interrupted", reason_code="reset_interrupted")
        status = 503 if exc.cause == "state_lock_unavailable" else 409
        return unsaved_error(str(exc), status, code="settings_publication_refused", reason_code=exc.cause)
    if isinstance(exc, (RecipientPreview, RecipientsUnconfirmed)):  # 409 with its preview (remote_recipients)
        return unsaved_error(str(exc), 409, code=exc.code, recipients=exc.view)
    if isinstance(exc, SettingsUndoUnavailable):
        return unsaved_error(str(exc), 409, code="settings_changed_elsewhere", reason_code="settings_undo_unavailable")

    for error, status, code in (
        (PackagedInstallationRefusal, 403, PACKAGED_BODY),
        (DeploymentPolicyRefusal, 403, MANAGED_BY_DEPLOYMENT),
        (BindingRefused, 400, "main_binding_invalid"),
        (SettingsLockUnavailable, 503, "settings_locked"),
        (SettingsDocumentBusy, 503, "settings_busy"),
        (SettingsDocumentUnreadable, 409, "settings_unreadable"),
        (SettingsChangedElsewhere, 409, "settings_changed_elsewhere"),
        (SettingsPreconditionFailed, 409, "settings_precondition_failed"),
    ):
        if isinstance(exc, error):
            return unsaved_error(str(exc), status, code=code)
    return None


def owner_write_guard(endpoint: Callable) -> Callable:
    """Map a REFUSED owner settings write to an honest typed response.

    Without it a contended lock or a failed precondition leaves the endpoint
    raising into Starlette's 500 handler, which says nothing about whether the
    file changed. Both refusals persist nothing, so both are safe to retry.

    Belongs ONLY on an endpoint that actually calls ``_owner_update_settings``
    (directly, or through ``_owner_write_settings``).
    On one that does not, it translates exceptions that cannot be raised, and
    the decoration itself becomes the claim that the endpoint is lock-guarded —
    which the next reader (and the last reviewer) will believe."""

    @functools.wraps(endpoint)
    async def _guarded(request: Request) -> JSONResponse:
        try:
            return await endpoint(request)
        except Exception as exc:
            if refusal := settings_write_refusal(exc):
                return refusal
            raise

    return _guarded


def owner_audit(request: Request, action: str, payload: Dict[str, Any]) -> None:
    """Record an owner action, including OS controls outside settings.json."""
    try:
        drive_root = request_drive_root(request)
    except Exception:
        from ouroboros import config

        drive_root = pathlib.Path(config.DATA_DIR)
    try:
        client = getattr(request, "client", None)
        append_jsonl(
            drive_root / "logs" / "events.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "owner_api_action",
                "action": str(action or ""),
                "client_host": str(getattr(client, "host", "") or ""),
                **{
                    key: value
                    for key, value in dict(payload or {}).items()
                    if "key" not in str(key).lower() and "secret" not in str(key).lower()
                },
            },
        )
    except Exception:
        log.debug("Failed to write owner API audit event", exc_info=True)


_owner_audit = owner_audit  # Existing settings writers retain their import surface.

# A settings write may declare where it came from, as a Pause press declares its author: a declaration
# grants nothing and identifies nobody (``client_host`` is never an actor). The app's own pages declare
# ``app``; a write without a valid declaration came from the ``api`` and its actor is ``not declared``.
SURFACE_HEADER, ACTOR_HEADER, TASK_HEADER = "X-Ouroboros-Surface", "X-Ouroboros-Actor", "X-Ouroboros-Task-Id"
APP_SURFACE = "app"
_SURFACE_RE = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_ROW_PHRASES = {  # the decisions the owner reads by name; any other key is said by its name
    "OUROBOROS_MODEL": "Main model: {old} → {new}.",
    "OUROBOROS_CONSCIOUSNESS_DAILY_USD": "Consciousness allowance: {old} → {new} USD per rolling 24 hours.",
    MONTHLY_BUDGET_KEY: "Limit for each month, in USD: {old} → {new}.",
    # The Main chat's own choice, which a word to Ouroboros can change: said as its capsule says it.
    "OUROBOROS_MAIN_CHAT_MODEL": "Model for new work in Main: {old} → {new}.",
    "OUROBOROS_MAIN_CHAT_PROCESSING": "Processing tier for new work in Main: {old} → {new}.",
}
# What those two say when empty, in the row's words (a tier is said without the word an Ultrafast is saved with).
_ROW_EMPTY = {"OUROBOROS_MAIN_CHAT_MODEL": "Main's model", "OUROBOROS_MAIN_CHAT_PROCESSING": "Default"}
# Who changed it, in the owner's words; the surface and the task stay in the event (DESIGN principle 7).
_ROW_ACTORS = {"ouroboros": "by Ouroboros", "owner": "by you"}


def declared_settings_origin(request: Request) -> Dict[str, str]:
    """``{surface, actor[, actor_task_id]}`` as the request declared them; malformed parts are dropped."""
    from ouroboros.task_results import validate_task_id

    headers = getattr(request, "headers", None) or {}
    surface = str(headers.get(SURFACE_HEADER) or "").strip().lower()
    actor = str(headers.get(ACTOR_HEADER) or "").strip().lower()
    origin = {"surface": surface if _SURFACE_RE.fullmatch(surface) else "api",
              "actor": actor if actor in PAUSE_AUTHORS else "not declared"}
    try:
        origin["actor_task_id"] = validate_task_id(headers.get(TASK_HEADER))
    except ValueError:
        pass
    return origin


def _withheld(key: str, change: Dict[str, Any]) -> str:
    """Why a change keeps only its key name: ``secret`` (the contract's registry, an owner-defined
    secret) or ``structure`` (rows, maps, a roster: they can carry credentials); ``""`` for a scalar."""
    from ouroboros.config import SETTINGS_DEFAULTS
    from ouroboros.secret_masking import is_custom_secret_setting_key
    from ouroboros.settings_setup_contract import SECRET_SETTING_KEYS, secret_provider_setting_keys

    if (key in SECRET_SETTING_KEYS or key in secret_provider_setting_keys()
            or is_custom_secret_setting_key(key, known_setting_keys=SETTINGS_DEFAULTS)):
        return "secret"
    for value in change.values():
        if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
            try:
                value = json.loads(value)
            except ValueError:
                continue
        if isinstance(value, (dict, list)):
            return "structure"
    return ""


def _shown(change: Dict[str, Any], side: str) -> str:
    if side not in change:
        return "not set"
    value = change[side]
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return (value or "empty") if isinstance(value, str) else json.dumps(value)


def _said(key: str, change: Dict[str, Any], side: str) -> str:
    """One side of a change in the row's words: the Main chat's own two settings by what they mean, any other as
    ``_shown`` says it."""
    if key in SUPERVISOR_AXES and side not in change:
        return "unknown"
    value = change.get(side, "")
    if key not in _ROW_EMPTY or not isinstance(value, str):
        return _shown(change, side)
    if key == "OUROBOROS_MAIN_CHAT_PROCESSING":
        from ouroboros.owner_model import PROCESSING_WORDS  # the tiers in the words the owner chose them by

        value = value.partition("@")[0]
        value = PROCESSING_WORDS.get(value, value) if value else ""
    return value or _ROW_EMPTY[key]


def settings_change_notice(changes: Dict[str, Dict[str, Any]], origin: Dict[str, str]) -> tuple[str, dict]:
    """One row (and one attribution) per save. A withheld or multiline value leaves only its key."""
    from ouroboros.host_notice import composed

    parts = []
    for key, change in changes.items():
        template, values = "{setting} changed.", {"setting": key}
        if "withheld" not in change and not any("\n" in str(value) for value in change.values()):
            template = _ROW_PHRASES.get(key, "{setting}: {old} → {new}.")
            values.update(old=_said(key, change, "old"), new=_said(key, change, "new"))
            if key in _ROW_PHRASES:
                del values["setting"]
        terms = {}
        for slot in ("old", "new"):
            if slot not in values:
                continue
            if term := _setting_selector_term(key, change.get(slot, "")):
                terms[slot] = term
            elif _own_word(change, slot):
                terms[slot] = {"text": values[slot]}
        parts.append({"template": template, "values": values, "terms": terms})
    actor = _ROW_ACTORS.get(origin.get("actor", ""), "outside the app")
    parts.append({"template": f"Changed {actor}.", "values": {}})  # actor is from the fixed table, not request text
    return composed("settings_changed", parts)


def _own_word(change: Dict[str, Any], side: str) -> bool:
    """Whether ``_shown`` says this side with the app's own word (``not set``, ``empty`` or the row's empty word)."""
    value = change.get(side)
    return side not in change or isinstance(value, str) and not value


def settings_change_text(changes: Dict[str, Dict[str, Any]], origin: Dict[str, str]) -> str:
    """English view of the settings receipt."""
    return settings_change_notice(changes, origin)[0]


def project_settings_changes(changes: dict, *, tokens: bool = False) -> dict:
    """The audit and HTTP share this whitelist; raw receipts can contain credentials."""
    projected = {}
    for key, change in changes.items():
        reason = _withheld(key, {side: change[side] for side in ("old", "new") if side in change})
        row = {"withheld": reason} if reason else {side: change[side] for side in ("old", "new") if side in change}
        if tokens and reason != "secret":
            row.update({field: change[field] for field in (("token",) if reason else ("token", "old_absent", "undo_unset", UNDO_FIELD))
                        if field in change})
        projected[key] = row
    return projected


def settings_receipt(changes: dict | None) -> dict:
    """No receipt is different from a receipt of no change. Projection cannot unsave bytes."""
    try:
        if changes is not None:
            return {"changes": project_settings_changes(changes, tokens=True)}
    except Exception:
        log.warning("Settings saved; public receipt unavailable", exc_info=True)
    return {"receipt": "unavailable"}


def record_settings_change(request: Request | None, changes: Optional[Dict[str, Dict[str, Any]]], *,
                           origin: Dict[str, str] | None = None) -> None:
    """Record one committed settings write: the writer's receipt, never a second reading of the file.

    One ``owner_api_action`` (``action="settings_changed"``) names every changed key: a scalar with its
    effective old/new, a secret or a structure as
    ``{"withheld": "secret"|"structure"}``, plus the declared origin. A write the app did not declare also
    puts one quiet System row (``settings_changed``) in Main; the app's own Save already says what it
    saved. Neither step can undo or fail the save."""
    try:
        from ouroboros.gateway.state_publication import settings_written

        settings_written(request)  # the post-save GET may otherwise join a pre-save production
        if not changes:
            return
        origin = origin or declared_settings_origin(request)
        projected = project_settings_changes(changes)
        owner_audit(request, "settings_changed", {**origin, "changes": projected})
        if origin["surface"] == APP_SURFACE:
            return
        from supervisor import message_bus
        from supervisor.state import control_value, load_state

        known, owner_chat = control_value(load_state(), "owner_chat_id")
        if known and owner_chat:  # a display-only backup value never addresses Main
            text, said = settings_change_notice(projected, origin)
            message_bus.send_with_budget(int(owner_chat), text, role="system", system_type="settings_changed",
                                         progress_meta=said)
    except Exception:
        log.warning("Settings saved; their change record or Main row failed", exc_info=True)


_CONTEXT_MODE_GENERIC = "New work in this room uses the updated context mode ({old} → {new})."
_CONTEXT_MODE_BY_ACTOR = {
    "owner": "New work in this room uses the updated context mode ({old} → {new}, changed by the owner).",
    "ouroboros": "New work in this room uses the updated context mode ({old} → {new}, changed by Ouroboros).",
}


def _processing_terms() -> dict[str, dict]:
    from ouroboros.owner_model import PROCESSING_WORDS

    return {tier: {"text": ("Flex" if tier == "economy" else word), "code": f"processing.tier.{tier}"}
            for tier, word in PROCESSING_WORDS.items() if tier} | {
                "": {"text": _ROW_EMPTY["OUROBOROS_MAIN_CHAT_PROCESSING"], "code": "processing.default"},
            }


def _setting_selector_term(key: str, value: Any) -> dict | None:
    """Closed control values only. The writer's original side (and its audit) is untouched."""
    if not isinstance(value, str):
        return None
    if key == "OUROBOROS_CONTEXT_MODE":
        from ouroboros.host_notice import context_mode_term

        return context_mode_term(value)
    if key == "OUROBOROS_MAIN_CHAT_PROCESSING":
        return _processing_terms().get("ultrafast" if value.startswith("ultrafast@") else value)
    return None


def settings_notice_catalog() -> dict[str, tuple[str, str]]:
    """Source keys a materialized settings row can use without another send."""
    from ouroboros.host_notice import CONTEXT_MODE_NAMES

    return {**{text: (text, "System receipt for the room's Context selector")
               for text in (_CONTEXT_MODE_GENERIC, *_CONTEXT_MODE_BY_ACTOR.values())},
            **{text: (text, "Context selector in Main and Projects") for text in CONTEXT_MODE_NAMES.values()},
            **{f"code:{term['code']}": (term["text"], "Processing tier selector for new work")
               for term in _processing_terms().values()},
            **{text: (text, "Settings change receipt in Main") for text in (
                *_ROW_PHRASES.values(), *_ROW_EMPTY.values(), "not set", "empty", "unknown", "{setting} changed.",
                *(f"Changed {actor}." for actor in (*_ROW_ACTORS.values(), "outside the app")))}}


def record_context_mode_change(request: Request, project_id: str, requested: str, old: str, new: str, *,
                               at: str | None = None) -> None:
    """Audit each save. A changed mode also reaches the room's history at its commit timestamp,
    so the mind can read the same change the human sees in the composer."""
    owner_audit(request, "context_mode", {"project_id": project_id, "context_mode": requested, "previous_context_mode": old})
    if not old or not new or old == new:
        return
    try:
        from supervisor import message_bus

        if project_id:
            from ouroboros.projects_registry import get_project

            chat = (get_project(request_drive_root(request), project_id) or {}).get("chat_id")
        else:  # the owner's primary chat once bound, else Main, as every owner notice is addressed
            from supervisor.schedule_notes import owner_chat_id

            chat = owner_chat_id(request_drive_root(request))
        if not chat:
            return
        from ouroboros.host_notice import CONTEXT_MODE_NAMES, context_mode_term, phrase

        actor = declared_settings_origin(request)["actor"]
        keys = {slot: term for slot, mode in (("old", old), ("new", new)) if (term := context_mode_term(mode))}
        text, said = phrase("context_mode_changed", _CONTEXT_MODE_BY_ACTOR.get(actor, _CONTEXT_MODE_GENERIC),
                            old=CONTEXT_MODE_NAMES.get(old, old), new=CONTEXT_MODE_NAMES.get(new, new),
                            terms=keys)
        message_bus.send_with_budget(int(chat), text, ts=at, role="system", system_type="context_mode_changed",
                                     progress_meta=said)
    except Exception:
        log.warning("Context mode saved; its System row failed", exc_info=True)


OWNER_SETTING_WRITERS = {
    "OUROBOROS_CONTEXT_MODE": "POST /api/owner/context-mode",
    "OUROBOROS_RUNTIME_MODE": "POST /api/owner/runtime-mode",
    "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": "POST /api/owner/auto-grant",
    "OUROBOROS_SAFETY_MODE": "POST /api/owner/safety-mode",
    "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "POST /api/owner/safety-mode",
    "OUROBOROS_MODEL_SAFETY": "POST /api/owner/safety-model",
    "OUROBOROS_MODEL_SAFETY_RECHECK": "POST /api/owner/safety-model",
    "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "POST /api/owner/safety-model",
    "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "POST /api/owner/safety-model",
    "OUROBOROS_SAFETY_OWNER_RULES": "POST /api/owner/safety-rules",
}


def _receipt_tier_entry(document: dict, effective: dict) -> None:
    """For receipt comparisons only, treat a retained legacy tier as an authored source of the effective map."""
    from ouroboros.model_slots import (MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY,
                                       retained_processing_pair)

    if legacy := retained_processing_pair(document):
        document[tiers] = [PROCESSING_PREFERENCE_KEY, legacy, effective[tiers]]


def setting_tokens(document: dict, keys: Sequence[str], *, raw: dict | None = None, effective: dict | None = None,
                   retained: dict | None = None) -> dict[str, str]:
    """Bind stored values, their choice markers and the effective facts a dependent edit stands on. Never hash a scalar secret."""
    from hashlib import sha256
    from hmac import digest
    from ouroboros.config import FLAG_SETTING_KEYS, normalize_settings_raw, retained_tier_fact, tier_edit_facts
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, MODEL_ROLE_OPTION_KEYS, _parse_model_list
    from ouroboros.server_runtime import SAVED_MODEL_ROLE_KEYS, apply_runtime_provider_defaults, settings_read_catalog
    from ouroboros.settings_defaults import explicit_blank_choices
    from ouroboros.settings_launch_inputs import LAUNCH_LIST_KEYS, has_role_map_layer, list_layer_key
    from ouroboros.settings_scales import LOCAL_FALLBACK_ONLY_KEY as only

    canonical = normalize_settings_raw(document)
    source = document if raw is None else raw
    if tiers in keys and (retained := retained_tier_fact(canonical) if retained is None else retained):
        if effective is None:
            effective = settings_in_place_of(source)
        canonical[tiers] = tier_edit_facts(canonical, effective, retained=retained)
    for key in SUPERVISOR_AXES:
        canonical.pop(key, None)
        if key in source:
            canonical[key] = source[key]
    blanks = explicit_blank_choices(canonical)
    tokens, served = {}, None
    for key in keys:
        if _withheld(key, {}) == "secret":
            continue
        entries = source if key in FLAG_SETTING_KEYS else canonical
        facts = [key in entries, entries.get(key)]
        if key in LAUNCH_LIST_KEYS:
            if effective is None:
                effective = settings_in_place_of(document)
            facts.extend((key, canonical.get(list_layer_key(key)), effective.get(key)))
        elif key in MODEL_ROLE_OPTION_KEYS:
            if effective is None:
                effective = settings_in_place_of(source)
            facts.extend((has_role_map_layer(canonical, key), effective.get(key)))
        elif key == "OUROBOROS_SUBAGENTS" and not str(facts[1] or "").strip():
            # No roster is saved: an edit stands on the one the read shows, which moves with Main and access.
            if effective is None:
                effective = settings_in_place_of(source)
            facts.append(settings_read_catalog(effective))
        elif key.startswith("USE_LOCAL_") or key in (
            *SAVED_MODEL_ROLE_KEYS, "OUROBOROS_WEBSEARCH_BACKEND", "OUROBOROS_WEBSEARCH_MODEL",
        ):
            # Conditional model edits bind the values shown in Settings, including inherited launch inputs.
            if effective is None:
                effective = settings_in_place_of(source)
            if served is None:
                served = apply_runtime_provider_defaults(effective)[0]
            if key == "OUROBOROS_MODEL_FALLBACKS":
                facts.extend((canonical.get(only), _parse_model_list(served.get(key))))
            else:
                facts.append(served.get(key))
        if key in blanks:
            facts.append(True)
        data = json.dumps(facts, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        tokens[key] = (digest(_CONNECTION_SALT, data, "sha256") if key in LAUNCH_LIST_KEYS else sha256(data).digest()).hex()[:24]
    return tokens


CONNECTION_CONDITION = "connection"  # ``if_unchanged`` value: one ``_meta.connections[].revision``, its id included
CONNECTION_EDIT_CONDITION = "connection_edit"  # the editor's raw/effective fields, including a connection that cannot send
_CONNECTION_SALT = secrets.token_bytes(32)  # this process's only: a revision never outlives it, nor is it stored
_REVISION_PROBE = "revision-probe"  # a model name of no connection's: only the connection's own facts differ


def _connection_digest(connection: str, payload: list) -> str:
    from hmac import digest

    text = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False, separators=(",", ":"))
    return f"{connection}#{digest(_CONNECTION_SALT, text.encode('utf-8'), 'sha256').hex()[:24]}"


def connection_revision(document: dict, connection: str, *, effective: dict | None = None) -> str:
    """Opaque ``<id>#<24 hex>`` for one dispatch target, never a model. OpenRouter binds its applied routing.
    The process salt reveals no value and Restart retires it.
    ``effective``: ``settings_in_place_of(document)`` when the caller already has it."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import _or_provider_value, resolve_target
    from ouroboros.provider_models import PROVIDER_KINDS

    kind = connection.partition("@")[0]
    if kind not in PROVIDER_KINDS:
        raise ValueError(f"'{connection}' names no API connection")
    settings = settings_in_place_of(document) if effective is None else effective
    try:
        target = resolve_target(f"{connection}::{_REVISION_PROBE}", settings, include_queue_aliases=False)
        facts: Any = {key: ({k: v for k, v in value.items() if k != "model"} if key == "capability_route" else value)
                      for key, value in target.items() if key not in ("resolved_model", "usage_model")}
        if kind == "openrouter":  # the routing as a request reads it, the document's global filter included
            facts["routing_applied"] = {**_or_provider_value(settings.get("OUROBOROS_OR_PROVIDER")),
                                        **_or_provider_value(target.get("provider_routing"))}
    except (ConnectionUnavailable, ValueError) as exc:
        facts = ["unavailable", type(exc).__name__, str(getattr(exc, "code", "") or "")]
    return _connection_digest(connection, [connection, facts])


def connection_edit_revision(document: dict, connection: str, *, effective: dict, dispatch: str = "") -> str:
    """Bind the Settings row as edited, even when off or incomplete; both compatible pairs can be exposed by an edit.
    A caller that already has the ordinary dispatch revision may supply it."""
    from ouroboros.provider_connections import find_row, settings_view
    from ouroboros.provider_models import BUILTIN_CONNECTION, COMPATIBLE_LEGACY_PAIR, PROVIDER_KINDS

    kind, _, name = connection.partition("@")
    read, rows = settings_view(effective)
    row = find_row(rows, kind, name or BUILTIN_CONNECTION)
    fields = [] if name else [flat for _field, flat, _secret in PROVIDER_KINDS[kind].fields if flat]
    if kind == "openai-compatible" and not name:
        fields.extend(COMPATIBLE_LEGACY_PAIR.values())
    return _connection_digest(connection, [dispatch or connection_revision(document, connection, effective=effective),
                                           row, {key: [read(key), document.get(key)] for key in fields}])


def connection_revisions(rows: list, document: dict, *, shown: dict | None = None) -> list:
    """``GET /api/settings`` ``_meta.connections`` with each row's ``revision`` (``connection_revision``). A row whose
    revision cannot be taken goes without one: nothing can then be bound to it, never a stand-in that would match."""
    out = []
    effective = settings_in_place_of(document)  # once for the whole list
    for row in rows:
        marked = dict(row)
        try:
            name = str(row.get("id") or "")
            revision = connection_revision(document, name, effective=effective)
            marked["revision"] = revision
            marked["edit_revision"] = connection_edit_revision(document, name,
                                                               effective=effective if shown is None else shown, dispatch=revision)
        except Exception:
            log.warning("Incomplete revision facts for connection %r", row.get("id"), exc_info=True)
        out.append(marked)
    return out


def connection_condition_valid(value: str) -> bool:
    from ouroboros.provider_models import PROVIDER_KINDS, connection_id, parse_model_route

    name, _, revision = value.partition("#")
    route = parse_model_route(f"{name}::{_REVISION_PROBE}")
    return bool(re.fullmatch(r"[0-9a-f]{24}", revision) and route.valid and route.kind in PROVIDER_KINDS
                and connection_id(route.kind, route.connection) == name)


def check_setting_tokens(document: dict, condition: Any, *, raw: dict | None = None,
                         effective: dict | None = None) -> None:
    if condition is None:
        return
    if not isinstance(condition, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in condition.items()):
        raise BindingRefused("Reload Settings. Each if_unchanged condition needs a setting name and its read token.")
    from ouroboros.config import SETTINGS_DEFAULTS

    connection_keys = (CONNECTION_CONDITION, CONNECTION_EDIT_CONDITION)
    keys = tuple(key for key in condition if key not in (*connection_keys, "ultrafast"))
    if any(key not in SETTINGS_DEFAULTS and key not in document for key in keys):
        raise BindingRefused("Unknown settings condition. Reload Settings and choose again.")
    for key in connection_keys:
        if key in condition and not connection_condition_valid(condition[key]):
            raise BindingRefused("Invalid connection revision. Reload Settings and choose the connection again.")
    actual = setting_tokens(document, keys, raw=raw, effective=effective)
    if set(keys) - set(actual):
        raise BindingRefused("Secret settings cannot have an 'if_unchanged' token")
    for key in connection_keys:
        if key in condition:
            name = condition[key].partition("#")[0]
            in_force = settings_in_place_of(document)
            revision = connection_revision(document, name, effective=in_force)
            actual[key] = (connection_edit_revision(document, name, effective=in_force if effective is None else effective, dispatch=revision)
                           if key == CONNECTION_EDIT_CONDITION else revision)
    if any(condition[key] != token for key, token in actual.items()):
        raise SettingsChangedElsewhere("Changed on another device. Reload the current value before saving.")


# Undo of a change from a stored value no new save may write (#5233): a finite budget at or below zero. A read token
# names a value, never a transition, so only a successful change receipt hands out the proof of its inverse: one random
# proof per key, held by this process alone (no history, no file, never a secret), presented by Undo beside the row's
# token and the old value, checked under the settings lock. The next commit that moves the stored key, or a restart,
# ends it; an unrelated edit, a read or a receipt that could not be taken does not.
UNDO_FIELD = "undo"
_UNDO_PROOF = re.compile(r"[0-9a-f]{32}")  # the one form a receipt hands out (``secrets.token_hex(16)``)
_UNDO_REFUSAL = "This Undo is no longer available. Reload Settings to see the current value."
_undo_proofs: dict[str, tuple[str, str, Any]] = {}  # key -> (proof, the change's token, the stored old value)


def undo_restorable(value: Any) -> bool:
    """A stored value only Undo writes again: a finite number at or below zero, never a flag."""
    try:
        return not isinstance(value, bool) and math.isfinite(number := float(value)) and number <= 0
    except (TypeError, ValueError, OverflowError):
        return False


def undo_shape_error(undo: Any, body: dict) -> str:
    """Why an ``undo`` field is malformed, else ``""``: each key it names is restored by the same body to a value only
    Undo writes (``undo_restorable``), under the change's token, with a proof of the form a receipt returns."""
    tokens = body.get("if_unchanged")
    if isinstance(undo, dict) and undo and isinstance(tokens, dict) and all(
            key in BUDGET_SETTING_KEYS and key in tokens and undo_restorable(body.get(key))
            and isinstance(proof, str) and _UNDO_PROOF.fullmatch(proof) for key, proof in undo.items()):
        return ""
    return f"{UNDO_FIELD} needs the proof from the change receipt of each setting it restores."


def normalize_budget_patch(body: dict, undo: Optional[dict]) -> str:
    """Use the normal budget policy unless that's the exact key presenting a proof for the locked writer."""
    for key in (key for key in BUDGET_SETTING_KEYS if key in body):
        value, error = parse_budget_setting(key, body[key])
        if error and key not in (undo or {}):
            return error
        if value is not None:
            body[key] = value
    return ""


def month_refusal(request: Request, body: Any) -> JSONResponse | None:
    """Prepare the monthly sum a save sets, before the settings lock: the sum as it is stored and, in place of whatever
    zone the body names, the one its months will turn in (``usage_days.sum_zone``: the page's own for a first sum, with
    this month's money already counted in it, which on a large ledger outlasts the time a writer may hold the lock).
    Answers the refusal of a value that is no sum, or of a first sum the ledger cannot count now."""
    if not isinstance(body, dict):
        return None
    named = body.pop(BUDGET_TIMEZONE_KEY, None)
    if MONTHLY_BUDGET_KEY not in body:
        return None
    try:
        body[MONTHLY_BUDGET_KEY] = parse_monthly_budget(body[MONTHLY_BUDGET_KEY])
    except ValueError as exc:
        return unsaved_error(str(exc), 400)
    if monthly_sum(body[MONTHLY_BUDGET_KEY]) is None:
        return None
    from ouroboros.usage_days import sum_zone
    from ouroboros.usage_ledger import UsageAccountingError

    try:
        body[BUDGET_TIMEZONE_KEY] = sum_zone(request_drive_root(request), named)
    except UsageAccountingError:
        log.warning("The monthly limit was not saved: the usage store did not answer", exc_info=True)
        return unsaved_error("What was spent this month could not be read, so the monthly limit was not saved. Try again "
                             "in a moment.", 503, code="month_unavailable")
    return None


def settle_month(document: dict, body: dict, written: dict, unset: Sequence[str], dropped: set) -> None:
    """What goes into the file beside the monthly sum, in the same commit, decided on the ``document`` this save replaces.
    A first sum starts its months in the zone ``month_refusal`` left in ``body`` and is dated; a higher one is dated as a
    raise, an Undo that brings it back too; without a sum all three facts leave (``MonthlyBudget``)."""
    if MONTHLY_BUDGET_KEY not in {*written, *unset}:
        return
    before, now = monthly_sum(document.get(MONTHLY_BUDGET_KEY)), monthly_sum(written.get(MONTHLY_BUDGET_KEY))
    if now is None:
        dropped.update(MONTHLY_BUDGET_FACTS)
    elif before is None:
        dropped.add(MONTHLY_BUDGET_RAISED_AT_KEY)
        written.update({BUDGET_TIMEZONE_KEY: body[BUDGET_TIMEZONE_KEY], MONTHLY_BUDGET_SINCE_KEY: utc_now_iso()})
    elif now > before:
        written[MONTHLY_BUDGET_RAISED_AT_KEY] = utc_now_iso()


def _undo_restores(undo: Optional[dict], condition: Optional[dict]) -> dict:
    """The stored values ``undo`` (as ``undo_shape_error`` admits it) proves it restores, after the token check."""
    restores = {}
    for key, proof in (undo or {}).items():
        held = _undo_proofs.get(key)
        if held is None or not secrets.compare_digest(proof, held[0]) or (condition or {}).get(key) != held[1]:
            raise SettingsUndoUnavailable(_UNDO_REFUSAL)
        restores[key] = held[2]
    return restores


def _settle_undo_proofs(before: dict, written: dict, changes: Optional[dict]) -> None:
    """After a commit, under its lock: a key the commit moved loses its proof, and its receipt row (none where the
    receipt could not be taken) gets a new one where the stored old value is one only Undo may write again."""
    for key in BUDGET_SETTING_KEYS:
        if before.get(key, _ABSENT) == written.get(key, _ABSENT):
            continue
        _undo_proofs.pop(key, None)
        row = (changes or {}).get(key)
        if row and row.get("token") and key in before and undo_restorable(before[key]):
            _undo_proofs[key] = (proof := secrets.token_hex(16), row["token"], before[key])
            row["undo"] = proof


def settings_read_view(*, strict: bool = False, snapshot_out: Optional[dict] = None) -> tuple[dict, dict]:
    """Effective values and authored keys from one read; a display can also retain its raw document and status."""
    from ouroboros import config

    reader = read_settings_json_strict if strict or snapshot_out is not None else read_settings_json_verified
    unreadable = False
    try:
        raw = reader(config.SETTINGS_PATH, behind_writer=True)
    except SettingsDocumentUnknown as exc:
        if strict:
            raise SettingsDocumentUnreadable(UNREADABLE_SETTINGS_REFUSAL) from exc
        raw, unreadable = None, True
    present = raw is not None or unreadable or (reader is read_settings_json_verified and config.SETTINGS_PATH.exists())
    observed = raw
    raw = normalize_context_mode_compat(raw, settings_path=config.SETTINGS_PATH, warn_ambiguous=True) if isinstance(raw, dict) else None
    document = config.normalize_settings_raw(raw or {})
    launch = {} if snapshot_out is not None else None
    view = config.settings_of_document(raw, present=present, sources_out=launch)
    if snapshot_out is not None:
        from ouroboros.server_runtime import SAVED_MODEL_ROLE_KEYS

        snapshot_out.update(raw=observed, unreadable=unreadable,
                            role_models_authored=[key for key in SAVED_MODEL_ROLE_KEYS if key in document or key in launch])
    return view, document


def settings_in_place_of(document: dict) -> dict:
    """What the loader reads for ``document`` with only the operator's own variables (``owner_authorship.in_force``)."""
    from ouroboros.gateway.owner_authorship import in_force

    return in_force(document)


def read_retained_tiers(current: dict, document: dict, *, chosen: bool, unauthored=()) -> bool:
    """A save that does not choose the role tier map (Settings names or unsets it; setup posts one other than it read)
    keeps a document's old tier (``model_slots.retained_processing_pair``): ``current``, the settings it puts in force,
    takes the map that saved document reads (the launch map, then that tier, on the routes the save puts in force)
    for every judgement and projection after it, not the map the earlier routes read. True when it read one."""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as TIERS, PROCESSING_PREFERENCE_KEY
    from ouroboros.model_slots import retained_processing_pair

    if (legacy := retained_processing_pair(document)) and not chosen:
        from ouroboros.settings_launch_inputs import has_role_map_layer, role_map_layer_key

        saved = {key: value for key, value in current.items() if key not in unauthored and key != TIERS}
        if has_role_map_layer(document, TIERS):
            saved.update({TIERS: document[TIERS], role_map_layer_key(TIERS): True})
        current[TIERS] = settings_in_place_of({**saved, PROCESSING_PREFERENCE_KEY: legacy})[TIERS]
        return True
    return False


def settings_roster_error(raw: Any, stored: dict, body: dict) -> str:
    """A switch-only edit is judged on the rows it switches: a stored twin pair never blocks another
    row's switch or the roster's own, while switching a twin keeps that twin. Other edits are judged whole."""
    from ouroboros.configured_subagents import (
        SUBAGENTS_SETTING, configured_subagents_dict, parse_configured_subagents, roster_engine_keys, roster_save_error,
    )

    try:
        before, after = (parse_configured_subagents(value) for value in (stored.get(SUBAGENTS_SETTING), raw))
    except (TypeError, ValueError):
        return roster_save_error(raw, stored, body)  # the authoritative parser and judge answer
    def seats(catalog, facts):
        return [({k: v for k, v in row.items() if k != "enabled"}, key)
                for row, key in zip(configured_subagents_dict(catalog)["items"], roster_engine_keys(catalog, facts))]
    old, new = seats(before, stored), seats(after, {**stored, **body})
    engines = [seat[1] for seat in new]
    switched = [seat[1] for seat, a, b in zip(new, before.items, after.items) if a.enabled != b.enabled]
    if old != new or any(engine is not None and engines.count(engine) > 1 for engine in switched):
        return roster_save_error(raw, stored, body)
    return ""


def settings_writer_fields(body):
    """Separate the recipient answer in a write envelope from the settings decision it accompanies."""
    from ouroboros.remote_recipients import CONFIRMATION_FIELD

    if isinstance(body, dict) and CONFIRMATION_FIELD in body:
        return {key: value for key, value in body.items() if key != CONFIRMATION_FIELD}
    return body


def settings_unset_keys(body: dict) -> tuple[str, ...]:
    """Undo may restore omission only for ordinary, non-secret settings; never owner controls."""
    from ouroboros.config import SETTINGS_DEFAULTS, ENDPOINT_AUTHORED_SETTINGS, ENDPOINT_WRITTEN_SETTINGS

    keys = body.get("unset", [])
    forbidden = set(OWNER_SETTING_WRITERS) | ENDPOINT_AUTHORED_SETTINGS | ENDPOINT_WRITTEN_SETTINGS | set(_CONTEXT_MODE_KEYS)
    if (not isinstance(keys, list) or any(not isinstance(key, str) or key not in SETTINGS_DEFAULTS
            or key in forbidden or key in body or _withheld(key, {}) == "secret" for key in keys)):
        raise ValueError("'unset' must list ordinary non-secret settings, without also assigning them")
    return tuple(keys)


def settings_document_digest() -> str:
    """What the settings document looked like at a given instant.

    A digest of the raw BYTES, not of a parsed dict: it identifies the file a write is
    about to replace. Exactly two answers can ever COMPARE EQUAL — a digest, and the
    absent sentinel. An unreadable file is neither: it is returned as a value that never
    equals anything, itself included, because a stable ``unreadable:PermissionError``
    token on both sides would let a swap between two DIFFERENT unreadable files satisfy
    the check. That is fail-OPEN, and it is reachable — a reader silently falls back to
    defaults when it cannot read the file, while the atomic rename still lands because
    the parent directory is writable. So an unreadable settings file refuses the write."""
    from hashlib import sha256
    from uuid import uuid4

    from ouroboros.config import SETTINGS_PATH

    try:
        return sha256(SETTINGS_PATH.read_bytes()).hexdigest()
    except FileNotFoundError:
        return "absent"
    except OSError as exc:
        return f"unreadable:{type(exc).__name__}:{uuid4()}"


def _owner_read_settings_raw(document_out: Optional[Dict[str, Any]] = None, *, strict: bool = False,
                             behind_writer: bool = False, raw_out: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Read settings for owner endpoints without applying runtime-mode ratchets.

    "Raw" is about the RATCHETS, never about the migrations: the document is normalized
    through ``config.normalize_settings_raw`` BEFORE the defaults are merged, exactly as
    ``load_settings`` does. Skipping that step made every renamed slot answer its shipped
    default while the legacy key it should have been promoted from sat untouched in the
    same mapping — and because these endpoints write the mapping back, the defaults the
    merge invented were persisted as owner choices and the rename migration never fired
    again. The READ is the loader's too: one verified primitive, so a pinned benchmark
    snapshot that changed refuses this reader exactly as it refuses ``load_settings``
    instead of serving the unverified file as defaults-with-a-document. Only the
    ratchets and the one-window context-pair persistence are skipped here. ``document_out``
    receives the normalized document alone: what the owner has authored, no defaults.

    ``strict`` (every write, and a form that judges a key against the document) tells an absent
    document, which is new and empty, from a present one that cannot be read as an object, which
    raises ``SettingsDocumentUnreadable`` instead of reading as defaults. It is the one strict read
    the skills' settings use (``read_settings_json_strict``). ``behind_writer`` (a reader outside
    the settings lock) reads a torn document once more behind that lock, as a skill's read does; a
    writer already holds the lock, which is not re-entrant, so it never asks for it."""
    from ouroboros import config as _config

    # An existing (even unreadable) document keeps the optional bounds it ran under.
    merged = _defaults_for_settings_document(_config.SETTINGS_PATH.exists())
    document: Dict[str, Any] = {}
    try:
        if strict:
            try:
                raw = read_settings_json_strict(_config.SETTINGS_PATH, behind_writer=behind_writer)
            except SettingsDocumentUnknown as exc:
                raise SettingsDocumentUnreadable(UNREADABLE_SETTINGS_REFUSAL) from exc
        else:
            raw = read_settings_json_verified(_config.SETTINGS_PATH)
        if isinstance(raw, dict):
            raw = normalize_context_mode_compat(
                raw, settings_path=_config.SETTINGS_PATH, warn_ambiguous=True,
            )
            document = _config.normalize_settings_raw(raw)
            if raw_out is not None:
                raw_out.update(raw)
    except (SettingsIntegrityError, SettingsDocumentUnreadable):
        raise
    except Exception as exc:
        if strict:
            raise SettingsDocumentUnreadable(UNREADABLE_SETTINGS_REFUSAL) from exc
        log.debug("Failed to read raw owner settings; using defaults", exc_info=True)
    if document_out is not None:
        document_out.update(document)
    merged.update(_config.normalize_effort_document(document))
    return merged


def _settings_document_present() -> bool:
    from ouroboros import config as _config

    try:
        return _config.SETTINGS_PATH.exists()
    except OSError:
        return True  # a document that cannot even be looked at is never an absent one


def _owner_settings_document(*, strict: bool = False) -> Dict[str, Any]:
    """The normalized settings document alone (what the owner authored, no defaults); ``strict`` as
    in ``_owner_read_settings_raw``, read outside the settings lock (never by a writer holding it), so
    a document a writer is replacing is read once more behind that lock instead of called unreadable."""
    document: Dict[str, Any] = {}
    _owner_read_settings_raw(document_out=document, strict=strict, behind_writer=strict)
    return document


def check_explicit_settings_choices(changes: Dict[str, Any]) -> None:
    """Judge the caller's explicit choices, not their disk-only representation."""
    from ouroboros.deployment_policy import DeploymentPolicyRefusal, choice_refusal

    if managed := next(filter(None, (choice_refusal(key, value) for key, value in changes.items())), ""):
        raise DeploymentPolicyRefusal(managed)  # even a choice the document already holds


class _SavedDocumentFields:
    """``fields_on_saved_document``'s transform. The writer hands it the authored document of its own
    single read under the lock, so the optional check and the merge judge exactly what is replaced."""

    def __init__(self, changes: Dict[str, Any], check: Optional[Callable[[Dict[str, Any]], str]]) -> None:
        self.changes, self.check = changes, check

    def __call__(self, document: Dict[str, Any]) -> Dict[str, Any]:
        refusal = str(self.check(document) or "") if self.check is not None else ""
        if refusal:
            raise SettingsPreconditionFailed(refusal)
        check_explicit_settings_choices(self.changes)
        return {**document, **self.changes}


def fields_on_saved_document(changes: Dict[str, Any],
                             check: Optional[Callable[[Dict[str, Any]], str]] = None) -> _SavedDocumentFields:
    """The ``_owner_update_settings`` transform of an incidental writer: exactly ``changes`` land on
    the document as it is on disk inside that lock, each an explicit choice. Nothing the merged read shows is
    authored beside them (a default, an environment value, an unauthored proposal); every other saved value keeps
    its saved form (``owner_authorship.saved_document``), a pending next-boot runtime mode included, so the
    ratchets meet only unchanged values, and a document this creates keeps the two task bounds in force.
    ``check`` (optional) judges that same document first; a non-empty reason refuses with
    ``SettingsPreconditionFailed`` and writes nothing."""
    return _SavedDocumentFields(changes, check)


class _SavedDocumentChoice:
    """One choice using both views of the locked read, with a check of what survived write normalization."""

    def __init__(self, choose: Callable, judge: Callable[[dict], None]) -> None:
        self.choose, self.judge_prepared = choose, judge


class DecidedSettings(dict):
    """What one Settings save decided (owner, 13.12.2026, #5044): ``_owner_write_settings`` lands these keys as
    explicit choices on the document as it is inside the lock, keeps every other saved value as saved
    (``owner_authorship``) and removes each key of ``dropped``. A plain mapping is a whole document."""

    def __init__(self, fields: Dict[str, Any], dropped: Iterable[str] = ()) -> None:
        super().__init__(fields)
        self.dropped = frozenset(dropped)


def _owner_write_settings(
    settings: Dict[str, Any],
    *,
    authored_keys: Sequence[str] = (),
    allow_context_lowering: bool = False,
    allow_safety_lowering: bool = False,
    precondition: Optional[Callable[[], str]] = None,
    boundary: Optional[CommitBoundary] = None,
    expected_digest: str = "",
    if_unchanged: Optional[dict] = None,
    unset: Sequence[str] = (),
    receipt_choices: Sequence[str] = (),
    commit_if_current: Optional[Callable[[Callable[[], None]], bool]] = None,
    drive_root: Optional[pathlib.Path] = None,
    undo: Optional[dict] = None,
    role_options: str = "",
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Write owner-controlled settings without applying the runtime-mode ratchet; returns the receipt.

    Skipping that ONE ratchet is the whole reason this writer exists; everything else comes from
    ``config.prepare_settings_for_persist``, the single point every persisting writer passes through.
    An endpoint that genuinely authors a disk-authored key (context mode, safety mode, the false
    compatibility tombstone) must name it in ``authored_keys`` — otherwise a POST about an unrelated key would
    author a mode decision out of the defaults merge that ``_owner_read_settings_raw`` performs.

    The settings lock is REQUIRED, not attempted: a timed-out acquisition raises
    ``SettingsLockUnavailable`` before the precondition runs and before anything is written, so a
    contended write can never be the one that skips the check it advertises.

    ``precondition`` (optional) is re-evaluated INSIDE that lock, immediately before the write, so
    an install-time transaction proves its eligibility against the state it is about to overwrite;
    a non-empty return value aborts with ``SettingsPreconditionFailed``. ``boundary`` (optional) is
    marked committed the moment the bytes land, so the caller can tell a failed save from a failed
    post-save step. ``DecidedSettings`` lands only the keys a save decided; ``undo`` as ``_owner_update_settings``."""
    decided = isinstance(settings, DecidedSettings)
    return _owner_update_settings(
        lambda _current: settings,
        authored_keys=(*authored_keys, *settings) if decided else authored_keys,
        allow_context_lowering=allow_context_lowering,
        allow_safety_lowering=allow_safety_lowering,
        precondition=precondition,
        boundary=boundary,
        whole_document=not decided, expected_digest=expected_digest, if_unchanged=if_unchanged, unset=unset,
        commit_if_current=commit_if_current, drive_root=drive_root, receipt_choices=receipt_choices, undo=undo,
        role_options=role_options,
    )


STALE_SETTINGS_READ_REFUSAL = (
    "The settings file changed while this change was being saved, so saving it would have "
    "overwritten that change; nothing was written. Try again."
)


def _owner_update_settings(
    transform: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]] | _SavedDocumentChoice,
    expected_digest: str = "",
    *,
    authored_keys: Sequence[str] = (),
    allow_context_lowering: bool = False,
    allow_safety_lowering: bool = False,
    precondition: Optional[Callable[[], str]] = None,
    boundary: Optional[CommitBoundary] = None,
    whole_document: bool = False,
    if_unchanged: Optional[dict] = None,
    unset: Sequence[str] = (),
    receipt_choices: Sequence[str] = (),
    commit_if_current: Optional[Callable[[Callable[[], None]], bool]] = None,
    drive_root: Optional[pathlib.Path] = None,
    undo: Optional[dict] = None,
    project_retained_main_tier: bool = False,
    role_options: str = "",
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Read, change and persist ONE settings document inside ONE settings lock.

    An owner endpoint changes a single decision inside a document it does not otherwise
    own, so it must read the whole document and write the whole document back. Doing that
    around the lock rather than inside it makes every such endpoint a last-writer-wins
    race: a concurrent owner change that lands between the read and the write is reverted
    key by key while this request answers "saved" (BIBLE P1). Here ``transform`` receives
    the settings as they are INSIDE the lock and returns the document to persist, or
    ``None`` to persist nothing — which is also how a no-change decision avoids rewriting
    the file at all.

    ``expected_digest`` closes the other half: an endpoint that took a DECISION from an
    earlier read (the previous mode, whether anything changed at all) passes the digest
    that read saw, and a mismatch refuses with ``SettingsPreconditionFailed`` before the
    transform runs. It is the same fingerprint precondition the onboarding transaction
    uses, and it deliberately over-refuses in two narrow cases — a write landing in the
    microseconds between digest and read, and a formatting-only rewrite of identical
    content — rather than risk under-refusing in any. Both cost one retry; the opposite
    error costs the owner a change they made.

    Everything else is the contract ``_owner_write_settings`` already advertised, now
    genuinely held: the lock is REQUIRED (a timed-out acquisition raises
    ``SettingsLockUnavailable`` before anything is read, checked or written), the
    persistence prologue (`config.prepare_settings_for_persist`, which proves the
    context/safety ratchets against the value ON DISK) runs while that lock is held rather
    than before it, and ``boundary`` flips the instant the bytes land. A transform receives the
    settings in force (document, environment, default) and its result lands by ``owner_authorship``:
    what it changed and what ``authored_keys`` names as an explicit choice (a wait card's role, the
    context pair), the document's own keys as saved, and a carried key only where leaving it out
    would move the value in force. So one decision, or one Settings save (``DecidedSettings``), moves no other
    value; an intentional ``whole_document`` (e.g. the Colab document) lands as handed over.

    The read is strict: only an absent document is new, and a present one that does not read as
    an object refuses every writer with ``SettingsDocumentUnreadable``, its bytes untouched. A
    ``fields_on_saved_document`` transform receives that one read's authored document. ``_SavedDocumentChoice``
    receives it beside the token-checked effective view and can check the prepared document before it lands.

    A waiting task may supply ``commit_if_current`` to commit inside its row transaction and publish the
    decision only after the file lands. A replay can return False without calling the commit.

    Returns the commit's receipt (``_committed_changes``), taken under the same lock after the bytes
    land; empty when nothing was written or nothing changed. A prior compatible route the write would bring
    back into force is retired before the bytes land, or the write is refused (``_retire_revived_prior_routes``);
    once the lock is released, a commit retires those its connections no longer serve
    (``_retire_unserved_prior_routes``). ``undo`` presents the proofs a budget's receipt returned: each
    key it proves lands exactly as stored before that change, or the write is refused."""
    from ouroboros import config as _config
    from ouroboros.provider_connections import plan_connection_revisions, record_connection_revisions, settings_snapshot

    _config._guard_live_settings_write()
    _config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    fd = _config._acquire_settings_lock()
    if fd is None:
        raise SettingsLockUnavailable(
            f"Another process is holding the settings lock ({_config._settings_lock_path()}); "
            "nothing was saved. Retry in a moment."
        )
    committed: Optional[Dict[str, Any]] = None
    try:
        if precondition is not None:
            refusal = str(precondition() or "")
            if refusal:
                raise SettingsPreconditionFailed(refusal)
        document: Dict[str, Any] = {}
        raw: Dict[str, Any] = {}
        read_snapshot = settings_snapshot()
        _owner_read_settings_raw(document_out=document, raw_out=raw, strict=True)
        if settings_snapshot() != read_snapshot:
            read_snapshot = None  # the read may straddle another write: no connection revision is carried from it
        if expected_digest and settings_document_digest() != expected_digest:
            raise SettingsPreconditionFailed(STALE_SETTINGS_READ_REFUSAL)
        from ouroboros.settings_integrity import skill_environ

        present, environ = _settings_document_present(), skill_environ()  # ONE environment for every judgement below
        view = in_force(raw if present else None, present=present, environ=environ)  # what the owner sees in force
        check_setting_tokens(document, if_unchanged, raw=raw, effective=view)
        restores = _undo_restores(undo, if_unchanged)
        exact = isinstance(transform, _SavedDocumentFields)
        proposed = (transform.choose(dict(view), dict(document)) if isinstance(transform, _SavedDocumentChoice) else
                    transform(dict(document) if exact else dict(view)))
        if proposed is None:
            return {}
        for key, old in restores.items():  # the inverse of the proven change, as stored
            if not undo_restorable(proposed.get(key)) or float(proposed[key]) != float(old):
                raise SettingsUndoUnavailable(_UNDO_REFUSAL)
            proposed[key] = old
        saved = saved_document(raw, document)
        to_write = dict(proposed)
        decided = set(authored_keys)
        from ouroboros.model_slots import (MODEL_PROCESSING_PREFERENCES_KEY as TIERS, MODEL_ROLE_OPTION_KEYS,
                                           PROCESSING_PREFERENCE_KEY, retained_processing_pair)
        from ouroboros.settings_launch_inputs import has_role_map_layer, persist_role_map_selection, role_map_layer_key

        if not whole_document:
            dropped = ()
            if isinstance(proposed, DecidedSettings):
                dropped = proposed.dropped
                decided.update(proposed)
                proposed = {**view, **saved, **proposed}
            else:
                decided.update(transform.changes if exact else changed_keys(proposed, view))
            if not present and not decided and not unset and commit_if_current is None:
                return {}  # it changes nothing in force: no document is created for it
            # A transform cannot delete disk-only choices by omitting what it never saw. A key it did see and
            # dropped stays dropped. The prologue still owns retirement of the old global tier.
            kept = {key: value for key, value in saved.items()
                    if key not in view and key not in decided and key != PROCESSING_PREFERENCE_KEY}
            if not exact and retained_processing_pair(saved):
                kept[PROCESSING_PREFERENCE_KEY] = saved[PROCESSING_PREFERENCE_KEY]
            to_write = landed_document(
                {key: value for key, value in {**kept, **(view if exact else {}), **proposed}.items() if key not in dropped},
                view=view, saved=saved, decided=decided, environ=environ)
            maps = decided.intersection(MODEL_ROLE_OPTION_KEYS)
            for key in (*unset, *maps):
                if key in MODEL_ROLE_OPTION_KEYS and (not role_options or key in unset):
                    to_write.pop(role_map_layer_key(key), None)
            if role_options and maps:
                persist_role_map_selection(to_write, saved, maps, role_options)
            if project_retained_main_tier:
                if not retained_processing_pair(document) or has_role_map_layer(document, TIERS):
                    raise SettingsChangedElsewhere("The old processing tier no longer applies. Reload Settings before saving.")
                # Leave automatic slots unauthored: the loader proposes them for the new route, then fills the old tier.
                main_choice = to_write.pop(TIERS)
                projected = in_force(to_write, environ=environ)
                to_write[TIERS] = _config.normalize_model_role_options(TIERS, projected[TIERS])[0] | main_choice
            # The prologue keeps what the rule landed (a pinned default included); a tier (map or chat) only as decided.
            authored_keys = tuple(key for key in to_write
                                  if key not in (TIERS, "OUROBOROS_MAIN_CHAT_PROCESSING") or key in decided)
            allow_context_lowering = allow_context_lowering or not present
        if TIERS not in decided and TIERS not in document:
            to_write.pop(TIERS, None)  # an unchosen projection never authors the map; the prologue keeps a legacy source
        if "OUROBOROS_CONTEXT_MODE" in authored_keys and "OUROBOROS_CONTEXT_MODE" in to_write:
            to_write.setdefault("OUROBOROS_CONTEXT_MODE_AUTO_LOW", "false")
            if "OUROBOROS_CONTEXT_MODE_AUTO_LOW" not in authored_keys:
                authored_keys = (*authored_keys, "OUROBOROS_CONTEXT_MODE_AUTO_LOW")
        from ouroboros.gateway.owner_effort import check_main_ultrafast, keep_chat_ultrafast

        # Main's Ultrafast binding judges the same document as deployment policy, before the prologue's effects.
        def judge_prepared(prepared):
            check_main_ultrafast(document, prepared, if_unchanged)
            if isinstance(transform, _SavedDocumentChoice):
                transform.judge_prepared(prepared)

        try:
            to_write = _config.prepare_settings_for_persist(
                to_write, authored_keys=authored_keys, unset=unset,
                allow_context_lowering=allow_context_lowering,
                allow_safety_lowering=allow_safety_lowering,
                explicit_role_options=dict.fromkeys(decided.intersection(MODEL_ROLE_OPTION_KEYS), role_options),
                drive_root=drive_root, whole_document=whole_document,
                judge=judge_prepared)
        except SettingsDocumentUnknown as exc:
            raise SettingsDocumentUnreadable(UNREADABLE_SETTINGS_REFUSAL) from exc
        # The Main chat's own Ultrafast: its confirmed write is judged here; any other write that moves it ends it.
        connection_plan = plan_connection_revisions(read_snapshot, document, to_write)
        if complete_routing := getattr(transform, "complete_routing", None):
            complete_routing(document, to_write, connection_plan)
        keep_chat_ultrafast(document, to_write, connection_plan, getattr(transform, "chat_ultrafast", None))
        _retire_revived_prior_routes(document, to_write)
        if present and not whole_document:  # each key keeps its place in the file, so a save that changes nothing
            to_write = {key: to_write[key] for key in (*raw, *to_write) if key in to_write}  # writes the same bytes

        def commit():
            nonlocal committed
            with _config._settings_integrity.settings_publication_boundary(
                drive_root if drive_root is not None else _config.DATA_DIR
            ):
                write_text_atomic(_config.SETTINGS_PATH, _config.serialize_settings(to_write), fsync=True)
                committed = to_write
                if boundary is not None:
                    boundary.commit()

        if commit_if_current is None:
            commit()
        elif not commit_if_current(commit):
            return {}  # a replay found this decision already saved
        record_connection_revisions(to_write, connection_plan["after"])  # still under the lock; never raises
        try:
            after = in_force(to_write, environ=environ)
            changes = _committed_changes(saved, to_write, view, after,
                                         before_document=raw if present else None,
                                         decided=decided.union(receipt_choices))
            mark_scalar_inverses(changes, saved, to_write, present=present, environ=environ)
            _settle_undo_proofs(raw, to_write, changes)
            if boundary is not None:
                boundary.receipt = settings_receipt(changes)
                if revision := (if_unchanged or {}).get(CONNECTION_EDIT_CONDITION):
                    # Bind to what this commit installed, never a separate read after the lock is released.
                    try:
                        boundary.receipt[CONNECTION_EDIT_CONDITION] = connection_edit_revision(
                            _config.normalize_settings_raw(to_write), revision.partition("#")[0], effective=after)
                    except Exception:
                        log.warning("Settings saved; installed connection revision unavailable")
            return changes
        except Exception:  # the bytes are saved; a receipt that cannot be taken never unsaves them
            log.warning("Settings saved; their change receipt could not be taken", exc_info=True)
            _settle_undo_proofs(raw, to_write, None)
            return None
    finally:
        _config._release_settings_lock(fd)
        if committed is not None:
            _retire_unserved_prior_routes(committed)
            saved_key_values()  # a key this write brought is hidden in this process's logs from here


PRIOR_ROUTE_REFUSAL = (
    "This change brings back a compatible connection whose permission from before the server check could not be "
    "withdrawn first, so saving it would have restored that permission; nothing was written. Try again."
)


def _retire_revived_prior_routes(saved: Dict[str, Any], written: Dict[str, Any]) -> None:
    """Before a write lands, inside its lock: a prior ``/v1`` route (``llm_ollama_guard``) whose connection the saved
    document no longer serves there is retired before this write can bring that connection back under its name at
    that endpoint. So a connection made again never takes the route up, whatever an earlier retirement left undone
    (``_retire_unserved_prior_routes`` and a start only try). Both documents are judged as the loader reads them. A
    route that cannot be retired refuses this write alone (``SettingsPreconditionFailed``); a write that brings
    none back asks nothing of the store."""
    from ouroboros.llm_ollama_guard import retire_prior_routes
    from ouroboros.provider_connections import served_compatible_addresses

    try:
        retire_prior_routes(lambda: served_compatible_addresses(saved if _settings_document_present() else None),
                            reviving=lambda: served_compatible_addresses(written))
    except Exception as exc:
        raise SettingsPreconditionFailed(PRIOR_ROUTE_REFUSAL) from exc


def _retire_unserved_prior_routes(written: Dict[str, Any]) -> None:
    """A committed write may have removed, switched off or moved a compatible connection: the ``/v1`` route it
    kept from before the unidentified-server check goes with it, for good (``llm_ollama_guard.retire_prior_routes``),
    judged on what this write saved as the loader reads it in place of the values still mirrored in the
    environment. Never fails the save; a route it could not retire is judged again at the next write or start."""
    try:
        from ouroboros.llm_ollama_guard import retire_prior_routes
        from ouroboros.provider_connections import served_compatible_addresses

        retire_prior_routes(lambda: served_compatible_addresses(written))
    except Exception:
        log.warning("Settings saved; a compatible connection's prior route could not be retired", exc_info=True)


def _committed_changes(saved: dict, written: dict, before: dict, after: dict, *,
                       before_document: dict | None, decided: set[str]) -> dict:
    """Each key one commit changed, with the token it installed, taken under the file lock.

    A key changed when its document entry did (presence or value, judged over the same types) and the
    value in force moved. ``old`` and ``new`` are the loader's in-place reads immediately before and
    after the commit. A carried coverage seed is not a setting this write decided."""
    from ouroboros import config
    from ouroboros.safety_config import supervisor_levels, supervisor_process_inputs
    from ouroboros.server_runtime import apply_runtime_provider_defaults
    from ouroboros.settings_defaults import EXPLICIT_BLANKS_KEY, explicit_blank_choices
    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS
    from ouroboros.settings_launch_inputs import LAUNCH_LIST_KEYS, has_role_map_layer, list_layer_key, role_map_layer_key

    held, put = config.coerce_settings_raw(dict(saved)), config.coerce_settings_raw(dict(written))
    for entries, effective in ((held, before), (put, after)):
        _receipt_tier_entry(entries, effective)
    old, new = (config.coerce_settings_raw(apply_runtime_provider_defaults(dict(view))[0]) for view in (before, after))
    prior = before_document or {}
    # Generic string coercion merges an inherited null with a saved JSON false. Use the held raw entries.
    held.update((key, prior[key]) for key in config.FLAG_SETTING_KEYS if key in prior)
    put.update((key, written[key]) for key in config.FLAG_SETTING_KEYS if key in written)
    for key in SUPERVISOR_AXES:
        if key not in prior:
            held.pop(key, None)
            if key not in decided:
                put.pop(key, None)  # receipt only; keep the actual commit and its existing migration semantics
    if any(held.get(key, _ABSENT) != put.get(key, _ABSENT) for key in SUPERVISOR_AXES):
        process_inputs = supervisor_process_inputs()  # before this endpoint's post-commit environment projection
        for values, raw in ((old, before_document), (new, written)):
            for key, axis in supervisor_levels(raw, environ=process_inputs).items():
                if "next_task" in axis:
                    values[key] = axis["next_task"]
                else:
                    values.pop(key, None)
    changes = {}
    layers = {list_layer_key(key): key for key in LAUNCH_LIST_KEYS}
    layers.update({role_map_layer_key(key): key for key in MODEL_ROLE_OPTION_KEYS})
    moved = explicit_blank_choices(held) ^ explicit_blank_choices(put)
    moved.update(key for marker, key in layers.items() if held.get(marker, _ABSENT) != put.get(marker, _ABSENT))
    role_authored = {key for key in decided.intersection(MODEL_ROLE_OPTION_KEYS)
                     if has_role_map_layer(written, key) and saved.get(key, _ABSENT) != written.get(key, _ABSENT)}
    moved |= role_authored
    # The facts of a monthly sum are the host's record of its save (``settle_month``), no change of their own to name.
    for key in sorted((held.keys() | put.keys() | moved) - layers.keys() - {EXPLICIT_BLANKS_KEY, *MONTHLY_BUDGET_FACTS}):
        if key not in moved and held.get(key, _ABSENT) == put.get(key, _ABSENT):
            continue
        sides = {"old": old.get(key, _ABSENT), "new": new.get(key, _ABSENT)}
        if sides["old"] != sides["new"] or key in role_authored:
            old_document = prior if key in SUPERVISOR_AXES else held
            changes[key] = {**{side: value for side, value in sides.items() if value is not _ABSENT},
                            **({"old_absent": True} if key not in old_document else {})}
    for key, token in setting_tokens(written, tuple(changes), effective=after).items():
        changes[key]["token"] = token
    return changes


_ABSENT = object()

# A trusted engine's silent period (``remote_session_policy``) has this one writer. It names the read tokens of the
# rows and the trust it binds to and of the value it replaces; the generic save never writes the key.
SILENT_PERIOD_CONDITION = ("OUROBOROS_ENGINE_CONNECTIONS", "OUROBOROS_ENGINE_TRUST", "OUROBOROS_ENGINE_SILENT_PERIODS")


class _SilentPeriodEngineMissing(LookupError):
    """The token-checked view has no engine by that name."""


@owner_write_guard
async def api_engine_silent_period(request: Request) -> JSONResponse:
    """``POST /api/engine-connections/{name}/silent-period`` (``EngineSilentPeriodRequest``): the period new sessions on
    that trusted engine get, answered ``{period_sec}``. Refusals are typed settings-write refusals that save nothing."""
    from ouroboros.gateway._helpers import request_json_or
    from ouroboros.gateway.settings import _run_settings_writer

    body = await request_json_or(request, None)
    if not isinstance(body, dict):
        return unsaved_error("The request body must be a JSON object.", 400, code="silent_period_invalid")
    return await _run_settings_writer(_save_silent_period, request, body)


def _save_silent_period(request: Request, body: Dict[str, Any]) -> JSONResponse:
    from ouroboros import remote_session_policy as policy

    name = str(request.path_params.get("name") or "")
    period, condition, choices = body.get("period_sec"), body.get("if_unchanged"), policy.period_choices()
    if (set(body) != {"period_sec", "if_unchanged"} or type(period) is not int or period not in choices
            or not isinstance(condition, dict) or set(condition) != set(SILENT_PERIOD_CONDITION)
            or not all(isinstance(token, str) and token for token in condition.values())):
        return unsaved_error(f"Send period_sec, one of {', '.join(map(str, choices))}, and if_unchanged with the read "
                             f"tokens of {', '.join(SILENT_PERIOD_CONDITION)}.", 400, code="silent_period_invalid")

    text = None

    def choose(view: Dict[str, Any], saved: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal text
        row = next((row for row in policy.saved_engine_rows(saved, view) if row["name"] == name), None)
        if row is None:
            raise _SilentPeriodEngineMissing(name)
        try:
            text = policy.chosen_silent_periods(saved, row, period)
        except LookupError:
            raise SettingsPreconditionFailed(f"{name!r} is not a trusted engine now, so its silent period was not "
                                             "saved. Reload Settings and trust the engine first.") from None
        return None if text is None else {**view, policy.SILENT_PERIODS_KEY: text}

    def still_bound(prepared: dict) -> None:
        if not policy.kept_silent_period(prepared, name, text):
            raise SettingsChangedElsewhere("The engine changed while this setting was being saved. Reload Settings.")

    try:
        with settings_document_mutation():
            changes = _owner_update_settings(_SavedDocumentChoice(choose, still_bound), if_unchanged=condition,
                                             authored_keys=(policy.SILENT_PERIODS_KEY,),
                                             drive_root=request_drive_root(request))
    except _SilentPeriodEngineMissing:
        return unsaved_error(f"No engine connection is named {name!r}.", 404, code="engine_connection_unknown")
    owner_audit(request, "engine_silent_period", {"engine": name, "period_sec": period})
    record_settings_change(request, changes)
    return JSONResponse({"period_sec": period})


__all__ = [
    "CommitBoundary", "DecidedSettings", "UNDO_FIELD", "undo_shape_error",
    "MANAGED_BY_DEPLOYMENT",
    "STALE_SETTINGS_READ_REFUSAL",
    "SettingsDocumentUnreadable",
    "SettingsLockUnavailable",
    "SettingsPreconditionFailed", "SettingsChangedElsewhere",
    "OWNER_SETTING_WRITERS", "CONNECTION_CONDITION", "connection_revision", "connection_revisions", "setting_tokens", "settings_receipt", "settings_read_view", "settings_in_place_of",
    "project_settings_changes", "settings_writer_fields", "settings_unset_keys", "settings_roster_error", "settings_write_refusal",
    "UNREADABLE_SETTINGS_REFUSAL", "month_refusal", "settle_month",
    "settings_document_mutation",
    "_CONTEXT_MODE_KEYS",
    "_owner_audit",
    "owner_audit",
    "_owner_read_settings_raw",
    "_owner_settings_document",
    "_owner_update_settings",
    "fields_on_saved_document",
    "_owner_write_settings",
    "api_engine_silent_period",
    "owner_write_guard",
    "post_commit_failure_response",
    "record_context_mode_change",
    "record_settings_change",
    "settings_document_digest",
    "unsaved_error",
]
