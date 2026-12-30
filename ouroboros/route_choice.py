"""The route of running work: live route settings and the discriminated route choice.

Two facts the loop lacked (R1 §6.0): whether a task's route follows its role or is the task's own
choice, and that a role's binding is a reference, not a value frozen when the turn opened. This
leaf answers both; it holds no model call and no checkpoint store of its own.

Live view. ``ROUTE_SETTING_KEYS`` (the role model slots, the web search Source its Model belongs to,
their local flags, accounts, windows, processing preferences, the OpenRouter routing preset, the owner's
manual tariffs, every provider key and the GitHub token) are read from the settings document as it is NOW, never from the
task's entry snapshot: a saved Main reaches work that follows Main on its next call, and a cleared or disabled key
stops every task's next send. The read has ``skill_settings()`` semantics (the full effective loader over
``skill_environ()``: an operator's own variable still stands in for a key the document leaves
unset; this process tree's own mirrored values never do, so a key the owner cleared cannot come
back from a reused worker's environment), memoised behind the document's stat and the operator
variables. A document that exists but cannot be read makes provider keys unavailable, never read from stale env; the
GitHub token stays as the task began: without one ``gh`` acts as its own sign-in, another person. A process with no
saved document (an operator-run one) keeps reading its environment as every other key. An absent key is not an empty one:
only a key the document holds answers for itself. A live owner choice for a role replaces its
configured route (``model_slots.route_binding``), and a deployment policy's managed key is read last,
as the policy lets it (``settings_integrity.runtime_setting``). Every other setting keeps the
task's entry snapshot (context mode, effort, review settings, the subagent catalog, access).

Choice. ``following(role)``: the acting route is the role's current binding, re-read at every new
logical call; a changed binding moves the route through the existing switch handover (an acting
route that differs for another reason, a card's reprepare, is left alone); ``explicit(source)``: the task's own route
(a configured row, a Presence turn, a task argument, ``switch_model``, a wait-card choice, an
adopted fallback, the room's chat model) stays until the mind returns to its primary. The choice rides the continuation
``route`` block; a checkpoint written without one is classified from what it did carry
(``classify_legacy``: a disclosed migration policy, never reconstructed intent).

Lead. Admission records a room's choice once in ``metadata.lead`` (``capture_lead``),
including a recorded follow of Main. The owner's work in the Main chat takes that chat's own
saved choice the same way; a schedule born there keeps following Main. Continue, Resume and
placement keep it; a separately started root reads its own destination. A carried model uses
role ``lead``: Auto account, the model's own window and default processing. Place and circle
models use the same carrier and derived role for place turns; a place's work takes its Project's.
Other Presence turns, delegated and autonomous work, role-named tasks and call turns keep their
own routing. Failures use the ordinary chain walk.

Processing. A room's own tier is stamped by the same admission into ``metadata.processing``
(``{"source": "room", "tier": ...}``; a room without one records the decided Default,
``{"source": "default"}``); an owner's card writes ``owner`` or Default. A model act never rewrites
the tier, and a tier act never moves the route. Continue and Resume keep the admission choice.
With no carrier (older work, or separate Place work outside its Project's ordinary route),
``model_slots`` uses the acting role's default resolution and Continue records Default. A separate
root reads its destination anew. The tier binds only its own calls; a helper captures its own.
A tier its owner confirmed for one destination (the Main chat's Ultrafast) also carries that destination
(``route``: ``[model, use_local, account]``) and answers only for a call bound to it (``task_processing``):
on a fallback, another model or profile given to the work or a moved Main, and for every helper, the default
resolution stands. A named profile is its name, never the account signed in to it: a call bound to it asks the
tier from the work's first one and after a new sign-in there, and that carrier is the work's own, by value, so
what the chat chooses later reaches only work admitted after it and a Continue keeps its copy. Auto carries the
source's pool. API work additionally carries a random revision of the saved connection, compared with the send's
own connection; a replacement or an unproven identity does not take the old tier.
"""

from __future__ import annotations

import copy
import contextlib
import contextvars
import json
import os
import threading
from typing import Any, Callable, Mapping, Optional, Tuple

from ouroboros import provider_models
from ouroboros.model_slots import (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY,
                                   MODEL_PROCESSING_PREFERENCES_KEY, MODEL_ROLE_SETTINGS,
                                   model_role_local_key)
from ouroboros.settings_defaults import SETTINGS_DEFAULTS, settings_env_keys
from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV, runtime_setting

#: Why an acting route is the task's own: the record names the chooser, never a model string.
CITED_LEAD_SOURCES = ("owner_words", "owner_press")
OWNER_LEAD_SOURCES = ("room", "owner", *CITED_LEAD_SOURCES)
LEAD_SOURCES = (*OWNER_LEAD_SOURCES, "mind", "place", "circle", "rules")  # rules: ``route_rules``
ROUTE_SOURCES = ("task_argument", "configured_row", "switch_model", "wait_card", "fallback", "presence", *LEAD_SOURCES)
LEAD_KEY = "lead"  # host-minted primary, including a recorded follow
LEAD_ROLE = "lead"  # no settings slot or role options
PROCESSING_KEY = "processing"  # host-minted processing tier of a root: its room's at admission, or the owner's
PROCESSING_SOURCES = ("room", "owner")
DEFAULT_PROCESSING = {"source": "default"}  # a decided Default: no tier of its own, the default resolution
ROLE_LABELS = {"main": "Main", "light": "Light", "safety": "Supervisor", "vision": "Vision",
               "consciousness": "Consciousness", "deep_review": "Deep self-review", "websearch": "Web search", LEAD_ROLE: "This work's model"}

ROUTE_CREDENTIAL_SETTING_KEYS: frozenset = frozenset(provider_models.ROUTE_CREDENTIAL_SETTING_KEYS)  # the kind table's
ROUTE_SETTING_KEYS: frozenset = frozenset({
    *MODEL_ROLE_SETTINGS.values(), *(key for key in SETTINGS_DEFAULTS if key.startswith("USE_LOCAL_")),
    MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY,
    "OUROBOROS_OR_PROVIDER", "OUROBOROS_WEBSEARCH_BACKEND", "OUROBOROS_ENGINE_CONNECTIONS", *ROUTE_CREDENTIAL_SETTING_KEYS,
    "OUROBOROS_MANUAL_PRICING", "GITHUB_TOKEN",  # a cleared tariff prices no next send, a removed token signs none
    # Where a new agent session runs: read as the document is now, so a choice reaches the next start (remote_placement).
    "OUROBOROS_SUBAGENT_COMPUTERS", "OUROBOROS_NEW_SESSIONS_COMPUTER", "OUROBOROS_ENGINE_TRUST",
    "OUROBOROS_MAIN_CHAT_MODEL", "OUROBOROS_ENGINE_SCOPES",  # remote recipients and consent for the next send
})
_EXPORTED_ROUTE_KEYS = frozenset(settings_env_keys()) & ROUTE_SETTING_KEYS
# The operator variables a read lets stand in, and the projection records that tell them from our echo.
_SIGNATURE_KEYS = (*sorted(ROUTE_SETTING_KEYS), PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV)

_VIEW_LOCK = threading.Lock()
_VIEW: Optional[tuple] = None  # (document stamp, operator-variable signature, effective document, env-shaped projection)
_UNPINNED = object()  # no scope held: distinct from a pinned unreadable view (None), which the scope must keep
_PINNED_VIEW: contextvars.ContextVar = contextvars.ContextVar("route_choice_pinned_view", default=_UNPINNED)
_PINNED_ENV: contextvars.ContextVar = contextvars.ContextVar("route_choice_pinned_env", default=None)
_PINNED_SNAPSHOT: contextvars.ContextVar = contextvars.ContextVar("route_choice_pinned_snapshot", default=_UNPINNED)


# --- the live view ------------------------------------------------------------------------------------

def _document_stamp() -> tuple:
    from ouroboros import config

    path = config.SETTINGS_PATH
    try:
        found = path.stat()
    except OSError:
        return (str(path), None)
    return (str(path), found.st_dev, found.st_ino, found.st_mtime_ns, found.st_size)


def _route_input_signature() -> tuple:
    """The task's launch evidence, else one process projection including the inputs underneath it."""
    from ouroboros.settings_integrity import _TASK_SETTINGS, process_shadows

    snapshot = _TASK_SETTINGS.get()
    env, inputs = (os.environ, process_shadows()) if snapshot is None else (snapshot.environ, snapshot.launch_shadows)
    return tuple((env.get(key), inputs.get(key)) for key in _SIGNATURE_KEYS)


def _project(effective: dict) -> dict:
    """The env-shaped spelling of the route keys, as ``apply_settings_to_env`` writes them (a blank Fallbacks
    stays present, role options canonical, structured values JSON); a key never exported to an environment
    (the connection rows) is spelled the same way for ``runtime_setting`` readers."""
    from ouroboros import config

    projected: dict = {}
    config.apply_settings_to_env(effective, environ=projected)
    for key in ROUTE_SETTING_KEYS - _EXPORTED_ROUTE_KEYS:
        value = effective.get(key)
        if value not in (None, ""):
            projected[key] = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return {key: projected[key] for key in ROUTE_SETTING_KEYS if key in projected}


_ABSENT: Tuple[dict, dict] = ({}, {})  # no saved document: the route keys read as every other key


def route_view(read_settings) -> Tuple[dict, dict]:
    """``(effective document, env-shaped projection)`` of what ``read_settings`` (a loader) reads over
    ``skill_environ``, normalized as every route consumer reads it. The live view is this read of the saved
    document; a deployment policy judges the document a write would save with the same read
    (``config.settings_of_document``), so an echo never stands in for a cleared key there either."""
    from ouroboros.server_runtime import apply_runtime_provider_defaults
    from ouroboros.settings_integrity import skill_settings

    effective = apply_runtime_provider_defaults(skill_settings(read_settings))[0]
    return effective, _project(effective)


def _route_view_reading() -> Tuple[Optional[Tuple[dict, dict]], tuple]:
    """The live route view paired with the ``_document_stamp`` of the document its keys were read from, as one
    reading: a caller witnesses that very document (``live_route_scope``) instead of re-statting it after the read.
    The cold read re-stats after loading and retries while a save moves the document, so the stamp and projection it
    memoises and returns are never a pair from two documents. No scope pin is consulted here; the caller holds one."""
    global _VIEW
    from ouroboros import config
    from ouroboros.settings_integrity import read_settings_json_verified

    stamp, signature = _document_stamp(), _route_input_signature()
    for _ in range(3):  # a save landing mid-read is a moment, not a steady state: bound the cold retries
        if stamp[1] is None:
            return _ABSENT, stamp
        view = _VIEW
        if view is not None and view[0] == stamp and view[1] == signature:
            return (view[2], view[3]), stamp
        with _VIEW_LOCK:
            view = _VIEW
            if view is not None and view[0] == stamp and view[1] == signature:
                return (view[2], view[3]), stamp
            try:
                if not isinstance(read_settings_json_verified(config.SETTINGS_PATH), dict):
                    return None, stamp
                effective, projection = route_view(lambda: config.load_settings_lock_held(_settings_lock_held=False))
            except Exception:
                return None, stamp
            if _document_stamp() == stamp and _route_input_signature() == signature:
                _VIEW = (stamp, signature, effective, projection)
                return (effective, projection), stamp
        stamp, signature = _document_stamp(), _route_input_signature()
    return None, stamp  # repeated churn: never memoise an unproven pair


def route_settings_view() -> Optional[Tuple[dict, dict]]:
    """``(effective document, env-shaped projection)`` of the route keys as the document reads now.

    ``_ABSENT`` (nothing served) while no document is saved: an operator-run process (a bench harness, an
    env-configured container) has nothing to resurrect, and its environment stays the configuration the
    ordinary readers serve. ``None`` when a document exists but could not be read (the verified reader
    refused it, or it does not decode): the failure is never memoised, so the next read tries again. The
    read takes no lock and persists no compatibility migration (writers rename atomically); integrity-pinned
    isolated runs keep the verified reader the loader already uses."""
    pinned = _PINNED_VIEW.get()
    if pinned is not _UNPINNED:
        return pinned
    return _route_view_reading()[0]


def _served(view: Optional[Tuple[dict, dict]], key: str, default: Any = None) -> Tuple[bool, Any]:
    """``(served, value)`` of a route key from one reading of the view."""
    if view is _ABSENT:
        return False, None
    if view is None:
        return (True, default) if key in ROUTE_CREDENTIAL_SETTING_KEYS else (False, None)
    return True, view[1].get(key, default)


def live_setting(key: str, default: Any = None) -> Tuple[bool, Any]:
    """``(served, value)`` of a route key for ``runtime_setting``: the live env-shaped value, ``default`` when
    the document leaves it unset or an unreadable document makes a credential key unavailable. ``served`` is
    False without a saved document, and for a non-credential key of an unreadable one: the caller keeps its
    entry view."""
    return _served(route_settings_view(), key, default)


def live_environ_overlay(env: dict) -> None:
    """The exported route keys of a child environment (``runtime_environ``), live."""
    view = route_settings_view()
    if view is _ABSENT:
        return
    for key in _EXPORTED_ROUTE_KEYS:
        if view is None:
            if key in ROUTE_CREDENTIAL_SETTING_KEYS:
                env.pop(key, None)
        elif key in view[1]:
            env[key] = view[1][key]
        else:
            env.pop(key, None)


def live_settings_overlay(settings: dict) -> None:
    """The route keys of a settings mapping (``runtime_settings``), live; values are private copies."""
    view = route_settings_view()
    if view is _ABSENT:
        return
    for key in ROUTE_SETTING_KEYS:
        if view is None:
            if key in ROUTE_CREDENTIAL_SETTING_KEYS:
                settings.pop(key, None)
        elif key in view[0]:
            settings[key] = copy.deepcopy(view[0][key])
        else:
            settings.pop(key, None)


# --- the choice ----------------------------------------------------------------------------------------

def following(role: str) -> dict:
    return {"kind": "following", "role": str(role or "main")}


def explicit(source: str) -> dict:
    return {"kind": "explicit", "source": str(source or "task_argument")}


def follows(choice: Any) -> str:
    """The role a choice follows live; ``""`` for an explicit choice or none."""
    return str(choice.get("role") or "main") if isinstance(choice, dict) and choice.get("kind") == "following" else ""


def box_checked(value: Any, *, typed: bool = False) -> bool:
    """A local box. A settings document is read by the loader's own spellings (``config.py``: ``true``/``1``/
    ``yes``/``on``), so a raw document answers as the runtime will after its load. The live settings arrive
    ``typed`` and are read as the Safety routing reads them (``true``/``1``), so the two never name different
    lanes for one value."""
    return str(value or "").strip().lower() in (("true", "1") if typed else ("true", "1", "yes", "on"))


def _runtime(key: str) -> Any:
    return runtime_setting(key, "")


def _typed(read: Callable[[str], Any]) -> bool:
    """Whether ``read`` answers with the live settings' typed spellings (``box_checked(..., typed=True)``)."""
    return read is _runtime or bool(getattr(read, "typed", False))


def live_reader() -> Callable[[str], Any]:
    """``_runtime`` over ONE reading, for a rule that asks several keys at once (a role's model and its box): a Settings
    save landing between per-key reads could name one configuration's model for the other's lane. The live view is read
    once; a key it does not serve (no saved document, or one that cannot be read) answers from the entry view over one
    copy of the process environment (``settings_integrity.entry_setting``), never from a later read. Inside
    ``live_route_scope`` it reuses that scope's one view and environment, so every reader there is the same reading."""
    from ouroboros.deployment_policy import effective_value
    from ouroboros.settings_integrity import SETTINGS_ENV_LOCK, entry_setting

    view = route_settings_view()
    environ = pinned_route_environ()
    if environ is None:
        with SETTINGS_ENV_LOCK:
            environ = dict(os.environ)

    def read(key: str) -> Any:
        if key not in ROUTE_SETTING_KEYS:
            return _runtime(key)
        served, value = _served(view, key, "")
        return effective_value(key, value) if served else entry_setting(key, "", environ)

    read.typed = True  # type: ignore[attr-defined]  # env-shaped, as ``runtime_setting`` serves it
    return read


def pinned_route_environ() -> Optional[dict]:
    """The one operator environment a scoped route reading captured, or None outside that scope."""
    return _PINNED_ENV.get()


def witnessed_settings_snapshot() -> Optional[tuple]:
    """The saved document's identity the credentials of a route read came from.

    Inside ``live_route_scope`` it is the document stamp of that scope's one reading — the same read as its view, in
    ``settings_snapshot``'s shape (no device number) — so a connection's revision is named for the very document its
    key was read from: a save landing after the capture leaves the two unequal, no dispatch account is bound, and the
    dispatch seam refuses the moved connection instead of sending an old model with a new account. Outside a scope it
    is the document as it reads now."""
    from ouroboros.provider_connections import settings_snapshot

    held = _PINNED_SNAPSHOT.get()
    return settings_snapshot() if held is _UNPINNED else held


@contextlib.contextmanager
def live_route_scope(*, read_only_settings: Mapping | None = None):
    """Keep a naming call's slot, target and dispatch witness on one reading (even if unreadable).

    Nested live scopes reuse that reading, including its environment fallback and same-read document stamp;
    dispatch still checks the connection. A read-only projection can instead bind its own effective settings,
    replacing any outer view for its duration without a witnessed dispatch revision.
    """
    from ouroboros.settings_integrity import SETTINGS_ENV_LOCK

    held = _PINNED_SNAPSHOT.get()
    if read_only_settings is not None:
        effective = dict(read_only_settings)
        environ = _project(effective)
        view, snapshot = (effective, environ), None
    elif held is not _UNPINNED:
        view, environ, snapshot = _PINNED_VIEW.get(), _PINNED_ENV.get(), held
    else:
        view, stamp = _route_view_reading()
        environ = pinned_route_environ()
        if environ is None:
            with SETTINGS_ENV_LOCK:
                environ = dict(os.environ)
        snapshot = None if stamp[1] is None else (stamp[0], stamp[2], stamp[3], stamp[4])
    view_token = _PINNED_VIEW.set(view)
    env_token = _PINNED_ENV.set(environ)
    snapshot_token = _PINNED_SNAPSHOT.set(snapshot)
    try:
        yield live_reader()
    finally:
        _PINNED_SNAPSHOT.reset(snapshot_token)
        _PINNED_ENV.reset(env_token)
        _PINNED_VIEW.reset(view_token)


def model_role_slot_override(task_metadata: Mapping, read: Callable[[str], Any] = _runtime) -> Optional[Tuple[str, bool]]:
    """The ``(model, use_local)`` pinned by a task's ``metadata.model_role``; ``None`` = Main.

    The one rule of a role's slot, for the runtime (``read`` = the live settings) and for a settings document
    (``read`` = its ``get``: what Dashboard › Costs and the Safety snapshot ask). A slot naming its model runs it
    on its own local box. An empty slot is Main's route (the same model, prefix and prompt cache), and only its
    own box, checked under a cloud Main, decides otherwise: Main's model on the local runtime (owner, В25=B for
    Consciousness; 2026-11-15 for Light, one rule for every Light call, the Safety Supervisor's included: its
    empty slot is Light's route). An unchecked box is the row's resting
    state and the shipped default ("Uses Main." on the Models page), so it never takes the role off a local Main
    (owner, 12.11, #3272); a local call never sends the model name (``llm.py``). Roles without a single-model
    slot (Main itself, the fallback chain) and unknown roles resolve to Main here; their effort and account
    binding still follow the role (``_initial_effort_for``, ``task_model_binding``).
    """
    metadata = task_metadata if isinstance(task_metadata, Mapping) else {}
    role = str(metadata.get("model_role") or "").strip().lower()
    key = MODEL_ROLE_SETTINGS.get(role)
    if not key or role in ("main", "fallback"):
        return None
    if role == "safety" and not str(read(key) or "").strip():
        role, key = "light", MODEL_ROLE_SETTINGS["light"]  # the Supervisor has no box: an empty slot checks on Light's route
    model = str(read(key) or "").strip()
    box = model_role_local_key(role)
    if not box:  # Vision, the Supervisor's own slot and the helper roles: the label is their lane
        return (model.removesuffix(" (local)"), model.endswith(" (local)")) if model else None
    use_local = box_checked(read(box), typed=_typed(read))
    if not model:
        if not use_local or box_checked(read("USE_LOCAL_MAIN"), typed=_typed(read)):
            return None
        return _main_of(read), True
    return model, use_local


def _main_of(read: Callable[[str], Any]) -> str:
    """Main's model as ``read`` holds it; a blank Main runs the shipped one, as ``model_slots._main_model``
    answers for the live settings."""
    if read is _runtime:
        from ouroboros.model_slots import _main_model

        return _main_model()
    return str(read("OUROBOROS_MODEL") or "").strip() or str(SETTINGS_DEFAULTS["OUROBOROS_MODEL"])


def following_route(role: str, llm: Any = None, read: Callable[[str], Any] = _runtime) -> Tuple[str, bool]:
    """The binding a following route uses NOW: the role's own slot (an empty one is Main's model, local when its
    own box is checked under a cloud Main), else Main and its local flag; ``llm`` is the loop's client if any,
    ``read`` the settings asked (the live ones, or a document's ``get``). Main runs where its route says: a remote
    Main is its explicit ``claudexor@<name>::…`` source, never a placement (``remote_placement``)."""
    slot = model_role_slot_override({"model_role": role}, read)
    if slot is not None:
        return slot
    model = str(llm.default_model() if llm is not None else _main_of(read))
    return model, box_checked(read("USE_LOCAL_MAIN"), typed=_typed(read))


def _local_flag(key: str) -> bool:
    return box_checked(runtime_setting(key, ""), typed=True)


def configured_references() -> dict:
    """Main's current route where it runs now (``following_route``), which rooms without a chosen model follow live."""
    model, use_local = following_route("main")
    return {"main": {"model": model, "use_local": use_local}}


def lead_snapshot(value: Any) -> Optional[dict]:
    """Validate the host carrier: a recorded follow (``chosen``: my human's own act), owner choice or Cyber Pro primary."""
    if not isinstance(value, Mapping):
        return None
    source = value.get("source")
    if source == "main":
        return {"source": "main", **({"chosen": True} if value.get("chosen") is True else {})}
    if (source not in LEAD_SOURCES
            or not isinstance(value.get("model"), str) or not value["model"].strip()
            or not isinstance(value.get("use_local"), bool)):
        return None
    carrier = {"source": source, "model": value["model"].strip(), "use_local": value["use_local"]}
    if source in CITED_LEAD_SOURCES and isinstance(value.get("cited"), str) and value["cited"]:
        carrier["cited"] = value["cited"]
    if source == "room" and value.get("copied") is True:
        carrier["copied"] = True  # the model the room started with: its owner did not choose it there
    return carrier


def processing_snapshot(value: Any) -> Optional[dict]:
    """Validate the host's processing carrier: ``{"source", "tier"}`` with a real tier, or the decided Default
    (``{"source": "default"}``); anything else is None, which reads as Default too. A tier confirmed for one
    destination keeps it (``route``: ``[model, use_local, account]``); one naming a route it cannot state is None."""
    from ouroboros.model_slots import normalize_call_tier

    if not isinstance(value, Mapping):
        return None
    if value.get("source") == "default":
        return dict(DEFAULT_PROCESSING)
    if value.get("source") not in PROCESSING_SOURCES:
        return None
    try:
        tier = normalize_call_tier(value.get("tier"))
    except ValueError:
        return None
    if not tier:
        return None
    carrier = {"source": value["source"], "tier": tier}
    if "route" in value:
        route = value["route"]
        if not (isinstance(route, (list, tuple)) and len(route) == 3 and isinstance(route[0], str) and route[0]
                and isinstance(route[1], bool) and isinstance(route[2], str)):
            return None
        carrier["route"] = list(route)
        if "connection" in value:
            from ouroboros.provider_connections import connection_account_matches

            if not connection_account_matches(value["connection"], *route[:2]):
                return None
            carrier["connection"] = value["connection"]
    elif "connection" in value:
        return None
    return carrier


def task_processing(metadata: Any, route: Any = None) -> str:
    """A root's carried tier, or ``""`` (the default resolution); a delegated child never reads one.

    A tier confirmed for one destination (the carrier's ``route``: the Main chat's Ultrafast) answers only for a
    call bound to that destination. ``route`` is the call's own ``(model, use_local, account)`` as its send binds
    it (``model_slots.route_binding``), or a callable giving it, read only for such a carrier. A call bound to any
    other destination, and a reader that names none (a helper taking the work's tier), reads the default
    resolution.

    Work carries its answer from admission. Auto is a pool; a named profile is compared by name alone. API needs
    the recorded connection's identity too (older carriers without a revision cannot prove it). The actual client
    checks it on the exact resolved target before building the payload."""
    if not isinstance(metadata, Mapping) or str(metadata.get("delegation_role") or "").lower() == "subagent":
        return ""
    carrier = processing_snapshot(metadata.get(PROCESSING_KEY))
    if not carrier:
        return ""
    if "route" in carrier:
        acting = route() if callable(route) else route
        if acting is None or list(acting) != carrier["route"]:
            return ""
        from ouroboros.provider_connections import api_connection_for_model, live_connection_account

        model, local = carrier["route"][:2]
        if api_connection_for_model(model, local):
            if not carrier.get("connection") or carrier["connection"] != live_connection_account(model):
                return ""
    return carrier.get("tier", "")


def task_lead(metadata: Any) -> Optional[dict]:
    """A root's carried model, else None; stray ``metadata.model`` never binds a root."""
    if not isinstance(metadata, Mapping) or str(metadata.get("delegation_role") or "").lower() == "subagent":
        return None
    carrier = lead_snapshot(metadata.get(LEAD_KEY))
    return carrier if carrier and carrier["source"] != "main" else None


#: An uncited start refused where my human's model choice binds (``control_models.start_choice``, ``start_refusal``).
BINDING_REFUSAL = "Your human's model choice for {where} binds. Cite their words to change it for this work."


def start_refusal(task: Mapping, room: Mapping | None) -> str:
    """An uncited start's own refusal, judged again on the room row its fresh admission commits under Q: the start
    named a model where no choice of my human's bound it (``mind``) or the one the room only began with (``room``), and
    they may have chosen another there since, before or during its promotion, in a room another admission registered
    or in the one the promotion did. "" in Main, where their choice does not bind, or where it binds that very model."""
    from ouroboros.composer_cognition import model_choice_binds, project_model_choice

    lead = lead_snapshot((task.get("metadata") or {}).get(LEAD_KEY)) if isinstance(task.get("metadata"), Mapping) else None
    if room is None or lead is None or lead["source"] not in ("mind", "room"):
        return ""
    chosen = project_model_choice(room)  # their routing rules bind as their own model does (``route_rules``)
    return BINDING_REFUSAL.format(where="this room") if chosen["kind"] == "rules" or (model_choice_binds(room) and (
        chosen["model"], chosen["use_local"]) != (lead["model"], lead["use_local"])) else ""


def capture_lead(task: dict, drive_root: Any, *, project: Mapping | None = None,
                 admitted: bool = False, settings: Mapping | None = None) -> None:
    """Stamp new owner roots once, from the canonical room, never an execution copy.

    Queue admission supplies its committed registry row under Q (``admitted=True``, None for Main)
    and the settings it read before Q (``settings``: the Main chat's choice is read from them), so
    this stamp performs no IO under Q. Conversation admission can supply the same strict room
    read before Q while taking live settings (``worker_chat_lane._stamp_admitted_choice``; the carrier's first
    step only where that stamped nothing). An existing carrier wins, including a recorded follow;
    a room whose choice is the routing rules adds their intent (``route_rules.admission_carriers``).
    Unreadable rooms leave no carrier and follow Main with a warning, so a later door can still
    stamp the choice. A programming error never masquerades as an unreadable room.

    Without a room, the owner's work takes the Main chat's own saved model and tier; a schedule
    born there records its follow of Main as before, whatever the chat chose.

    Other roots take the room's tier even with a named model. Separate Place work takes the
    Project tier only with its ordinary choice. Continue and retry keep their original tier.
    """
    from ouroboros.composer_cognition import (
        MAIN_REFERENCE, main_chat_choice, ordinary_model_choice, project_model_choice, project_processing_choice,
        read_room,
    )
    from ouroboros.extension_late_result import restricted_return
    from ouroboros.route_rules import INTENT_KEY, admission_carriers
    from ouroboros.settings_integrity import _actor_scope, SettingsIntegrityError

    given = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    canonical_root, actor = _actor_scope(task, drive_root)
    place = bool(actor.get("presence") and not task.get("_presence_turn"))
    # Autonomous Place roots get their own recipient stamp here, like scheduled ones; turns and wakes have their own doors.
    place_root = place and not actor.get("scheduled")
    if (restricted_return(task)
            or str(task.get("model_role") or "").lower() in MODEL_ROLE_SETTINGS
            or str(given.get("model_role") or "").lower() in MODEL_ROLE_SETTINGS
            or actor.get("parent_task_id") or (actor.get("autonomous") and not place_root)
            or str(task.get("delegation_role") or given.get("delegation_role") or "").lower() == "subagent"
            or (task.get("actor_id") == "consciousness" and not actor.get("scheduled") and not place_root)):
        return
    project_id = str(task.get("project_id") or given.get("project_id") or "")
    # The new work of a schedule's turn inherits its writer, not its occurrence; do not change its routing authority.
    separate_place = place_root or (place and bool(project_id) and task.get("source") == "presence_promote"
                                    and not (given.get("schedule_id") or given.get("schedule_occurrence")))
    # Only fresh admission captures a tier; older work without one keeps Default (#2547).
    try:
        first = int(task.get("_attempt") or 1) <= 1
    except (TypeError, ValueError):
        first = True
    from ouroboros.remote_recipients import STARTED_KEY
    lead = not (LEAD_KEY in given or task.get("model")) and (  # a place's work already running stays on Main
        not place_root or bool(project_id) and first and not given.get("continuation"))
    named = task_lead(given) if separate_place and project_id and not given.get("continuation") else None
    tier = (lead or not separate_place or named is not None) and PROCESSING_KEY not in given and first
    stamp = STARTED_KEY not in given and first
    if not (lead or tier or stamp):
        return
    metadata = task.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        return
    copied, bound = False, {}
    try:
        room = project if admitted or project is not None else read_room(canonical_root, project_id)
        if room is not None:
            choice, own = project_model_choice(room), project_processing_choice(room)
            copied = room.get("model_choice_copied") is True
        elif actor.get("scheduled") or place_root:
            choice, own = dict(MAIN_REFERENCE), ""
        else:
            saved = main_chat_choice(settings)
            choice, own = saved["model_choice"], saved["processing_choice"]
            bound = _processing_destination(saved)  # what Ultrafast was confirmed for
    except (OSError, ValueError, SettingsIntegrityError):
        import logging

        logging.getLogger(__name__).warning("Room model choice unreadable for %s; admitted on Main",
                                            project_id or "Main", exc_info=True)
        return
    if lead:  # the room's, never called its owner's choice
        carriers = admission_carriers(choice, copied, project_id, settings, live=not admitted)
        # Routing rules for owner work do not pass to a place's: its consent is judged on the ordinary model.
        metadata.update({key: value for key, value in carriers.items() if not (place_root and key == INTENT_KEY)})
    ordinary = ordinary_model_choice(choice)
    if tier and (named is None or (named["model"], named["use_local"]) == (ordinary.get("model"), ordinary.get("use_local"))):
        # The room's own tier, once: a later change of the room reaches only work admitted after it.
        metadata[PROCESSING_KEY] = ({"source": "room", "tier": own, **bound}
                                    if own else dict(DEFAULT_PROCESSING))
    if stamp:
        _stamp_started_recipient(task, room, project_id, actor, ordinary, settings)


def _stamp_started_recipient(task: dict, room: Mapping | None, project_id: str, actor: Mapping,
                             choice: Mapping, settings: Mapping | None) -> None:
    from ouroboros.consciousness_authority import WORK_KIND_CONSCIOUSNESS, is_consciousness_origin
    from ouroboros.remote_recipients import MAIN_CHAT_SCOPE, STARTED_KEY, started_recipient

    tid = str(task.get("id") or task.get("task_id") or "").strip()
    if not tid or (project_id and (not isinstance(room, Mapping)
            or (room.get("project_id") or room.get("id") or project_id) != project_id
            or room.get("lifecycle") not in (None, "active"))):
        return
    metadata = task["metadata"]
    carrier = lead_snapshot(metadata.get(LEAD_KEY))
    named = carrier and carrier["source"] != "main"
    if named:
        model, local = carrier["model"], carrier["use_local"]
    elif task.get("model"):
        model, local = str(task["model"]), bool(task.get("use_local_model"))
    else:
        model, local = following_route("main", read=settings.get if settings is not None else _runtime)
    place = bool(actor.get("presence"))
    stamp_room = room if project_id and (named or task.get("model") or (place or not carrier) and (
        choice.get("kind") == "model")) else None  # a place's work may follow Main where its Project does not
    scope = "main"
    # A place's work with no model of its own runs on Main's route (``bind_task_route``) whoever started it: only Main's
    # consent can have stood for it there, never consciousness' alone.
    if not project_id and (named or task.get("model") or not place) and (
            is_consciousness_origin(metadata) or metadata.get("work_kind") == WORK_KIND_CONSCIOUSNESS):
        scope = "consciousness"
    elif not (project_id or place or actor.get("scheduled")) and (named or task.get("model")):
        # New Send keeps what its acceptance assigned; the chat may already show a later pick. A root started with
        # a named model outside that path needs the chat's currently saved choice, not authority from an old pick.
        chosen_here = (model, local) == (choice.get("model"), choice.get("use_local"))
        admitted_here = bool(named and carrier["source"] == "room" and task.get("_is_direct_chat")
                             and actor.get("chat_id") in (1, "1"))
        if actor.get("chat_id") in (None, "", 1, "1") and (chosen_here or admitted_here):
            scope = MAIN_CHAT_SCOPE
    try:
        if stamped := started_recipient(model, local, scope=scope, settings=settings, room=stamp_room,
                                        task_id=tid, project_id=project_id, place=place):
            metadata[STARTED_KEY] = stamped
    except Exception:
        import logging

        logging.getLogger(__name__).warning("Remote start stamp unreadable for %s", project_id or "Main", exc_info=True)


def _processing_destination(saved: Mapping) -> dict:
    return {key: saved[f"processing_{key}"] for key in ("route", "connection")
            if saved.get(f"processing_{key}") is not None}


def new_work_carriers(assigned: Any) -> dict:
    """The lead and tier a message accepted as new work starts on, as its turn's carriers: what its acceptance
    assigned from the room's saved choice (``message_ingress.new_work_choice``), so ``capture_lead`` adds nothing
    and a later change of the room reaches only work admitted after it. ``{}`` for anything else."""
    choice = assigned.get("model_choice") if isinstance(assigned, Mapping) else None
    if not isinstance(choice, Mapping):
        return {}
    from ouroboros.route_rules import admission_carriers  # the rules add their intent, its acceptance's revision
    carriers = admission_carriers(choice, assigned.get("model_choice_copied") is True, assigned.get("routing_room"),
                                  None, assigned.get("routing_revision"), local_only=assigned.get("routing_local_only"),
                                  policy_absent=assigned.get("routing_policy_absent"))
    return carriers and {**carriers, PROCESSING_KEY: processing_snapshot({
        "source": "room", "tier": assigned.get("processing_choice"), **_processing_destination(assigned),
    }) or dict(DEFAULT_PROCESSING)}


def _metadata(ctx: Any) -> dict:
    metadata = getattr(ctx, "task_metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def _cognition(metadata: Mapping) -> Tuple[dict, str]:
    """A child's frozen parent cognition and its configured row kind."""
    cognitive = metadata.get("parent_cognitive_route")
    actor = metadata.get("configured_subagent")
    kind = str(((actor.get("route") if isinstance(actor, dict) else None) or {}).get("kind") or "")
    return (cognitive if isinstance(cognitive, dict) else {}), kind


def opening_role(ctx: Any) -> str:
    """The role a turn opened on when it carried no model of its own: an explicit follow Main
    carrier follows Main without overwriting ``model_role``; a nanny of a following parent follows
    that parent's role; a role-named task (a consciousness wake) its slot; everything else Main."""
    metadata = _metadata(ctx)
    lead = lead_snapshot(metadata.get(LEAD_KEY))
    if lead and lead.get("source") == "main":
        return "main"
    cognitive, kind = _cognition(metadata)
    if kind == "agent_session" and cognitive.get("follows_role"):
        return str(cognitive["follows_role"])
    primary = getattr(ctx, "primary_route", None)
    role = str(metadata.get("model_role") or (primary.get("role") if isinstance(primary, dict) else "") or "")
    role = role.strip().lower()
    return role if role in MODEL_ROLE_SETTINGS and role not in ("main", "fallback") else "main"


def opening_choice(ctx: Any) -> dict:
    """How this turn chose its primary: the model the task carries (explicit), else its role (following)."""
    if str(getattr(ctx, "task_model_override", "") or "").strip():
        return explicit(str(getattr(ctx, "task_route_source", "") or "") or "task_argument")
    return following(opening_role(ctx))


def open_route(ctx: Any, llm: Any) -> Tuple[str, bool, dict]:
    """The route a turn opens on and its choice."""
    override = str(getattr(ctx, "task_model_override", "") or "").strip()
    local_override = getattr(ctx, "task_use_local_override", None)
    ctx._route_binding = None  # the binding a following route last resolved to (``round_route``)
    if override:
        return override, bool(local_override), opening_choice(ctx)
    role = opening_role(ctx)
    model, use_local = ctx._route_binding = following_route(role, llm)
    return model, use_local, following(role)


def _dispatch_source(metadata: Mapping) -> str:
    cognitive, kind = _cognition(metadata)
    by_parent = {"delegator": "configured_row", "parent_fallback": "fallback", "parent_switch": "switch_model"}
    if kind == "agent_session" and cognitive.get("chosen_by") in by_parent:
        return by_parent[str(cognitive["chosen_by"])]
    return "configured_row" if kind == "api_model" else "task_argument"


def bind_task_route(ctx: Any, task_metadata: Mapping, *, presence: bool, admission_author: Any = None) -> None:
    """At dispatch, the model a task carries binds its route: a configured row, a Presence turn, a lane child,
    a nanny of a parent that chose its own route, owner work its admitted lead. A nanny of a
    following parent and a role-named task carry none and open on that role's current binding instead
    (``open_route``). Idempotent: an amended resolution rebinds."""
    ctx.task_model_override = ctx.task_use_local_override = ctx.task_route_source = None
    if report_ref := (admission_author or {}).get("late_report_ref"):
        ctx._late_report_ref = report_ref
        ctx._late_result_route = dict(task_metadata.get("_late_result_route") or {})
    if route := getattr(ctx, "_late_result_route", None):
        ctx.task_model_override, ctx.task_use_local_override = route["model"], route["use_local"]
        ctx.task_route_source = "task_argument"
        ctx.exact_model_route = True
        return
    delegated = str(task_metadata.get("delegation_role") or "").lower() == "subagent"
    cognitive, kind = _cognition(task_metadata)
    if not delegated:
        lead = lead_snapshot(task_metadata.get(LEAD_KEY))
        if lead and lead.get("source") == "main":
            return
        carrier = task_lead(task_metadata)
        if carrier:
            ctx.task_model_override, ctx.task_use_local_override = carrier["model"], carrier["use_local"]
            ctx.task_route_source = carrier["source"]
            return
        if not presence:
            return
    if delegated and kind == "agent_session" and cognitive.get("follows_role"):
        return
    model = str(task_metadata.get("model") or "").strip()
    if model:
        ctx.task_model_override = model
        ctx.task_route_source = "presence" if presence else _dispatch_source(task_metadata)
        if "use_local_model" in task_metadata:
            ctx.task_use_local_override = bool(task_metadata.get("use_local_model"))


def refresh_primary(ctx: Any, primary: dict, role: str, llm: Any = None, *, reconcile: bool = True) -> None:
    """Refresh a followed primary under the caller's settings view, on the work or its preview."""
    from ouroboros.compatible_profiles import route_choice_excluded
    if role and not route_choice_excluded(ctx, role, reconcile=reconcile):
        primary["model"], primary["use_local"] = following_route(role, llm)
def round_route(ctx: Any, llm: Any, acting: Tuple[str, bool], *, reconcile: bool = True) -> Optional[Tuple[str, bool]]:
    """Only a Settings move changes a following binding. A pending return can still point to an older save."""
    choice = getattr(ctx, "route_choice", None)
    if not isinstance(choice, dict): return None
    from ouroboros.compatible_profiles import _reconcile_lock, carry_followed_move_exclusion, route_choice_excluded
    opening, primary, rec = opening_choice(ctx), getattr(ctx, "primary_route", None), reconcile
    with _reconcile_lock(ctx), live_route_scope():
        if (open_role := follows(opening)) and isinstance(primary, dict) and primary.get("model"):
            refresh_primary(ctx, primary, open_role, llm, reconcile=rec); rec = False
        if not (role := follows(choice)) or route_choice_excluded(ctx, role, reconcile=rec): return None
        acting = (str(acting[0] or ""), bool(acting[1]))
        bound = tuple(getattr(ctx, "_route_binding", None) or acting)
        current = following_route(role, llm)
        if current in (acting, bound):
            pending = (getattr(ctx, "active_model_override", None), bool(getattr(ctx, "active_use_local_override", False)))
            if not pending[0] or not getattr(ctx, "active_role_override", None) or current == pending: return None
        if not carry_followed_move_exclusion(ctx, role, current, reconcile=False): return None
        ctx._route_binding = current
        if "attempt_source" in choice: ctx.route_choice = following(role)  # the old send's chooser does not sign a Settings move
    return current


#: A refused call's wait yields with this reason when the role its turn follows moved (``following_moved``).
ROUTE_MOVED_WAKE = "route_moved"
#: A waiting API call retries its own model when its saved connection changed or became usable again.
CONNECTION_UPDATED_WAKE = "connection_updated"
_HELPER_SLOT_ROLES = frozenset(role for role in MODEL_ROLE_SETTINGS if role not in ("main", "fallback"))


def api_connection_watch_state(model: str, use_local: bool) -> Optional[Tuple[str, bool]]:
    """``(revision_or_empty, usable_now)`` for an API route; ``None`` for local or subscription routes."""
    if use_local or not str(model or "").strip():
        return None
    from ouroboros.provider_connections import (
        CONNECTIONS_KEY, api_connection_for_model, connection_configured, connection_rows, live_connection_account,
    )
    from ouroboros.provider_models import parse_model_route

    if not api_connection_for_model(model, False):
        return None
    route = parse_model_route(model, use_local=False)
    read = lambda key, default="": (val if (val := _runtime(key)) is not None else default)
    return (live_connection_account(model), connection_configured(route, read, connection_rows(_runtime(CONNECTIONS_KEY))))


def _slot_role_binding(role: str) -> Tuple[str, bool, str]:
    from ouroboros.model_slots import kept_route_binding, safety_route
    with live_route_scope():
        return kept_route_binding(*(safety_route() if role == "safety" else following_route(role)), role)


def _helper_role_follows_settings(waiter: Any, role: str) -> bool:
    if role not in _HELPER_SLOT_ROLES or role in (getattr(waiter, "overrides", None) or {}):
        return False
    from ouroboros.deployment_policy import managed_model_roles
    return role not in managed_model_roles()


def _fallback_watch_state() -> tuple:
    from ouroboros import config
    from ouroboros.model_slots import kept_route_binding

    local = _local_flag("USE_LOCAL_FALLBACK")
    return tuple((kept_route_binding(t.model_id, local, f"fallback:{i}"), api_connection_watch_state(t.model_id, local))
                 for i, t in enumerate(config.fallback_candidate_targets(preserve_slots=True)))


local_flag = _local_flag


def primary_wait_holds(ctx: Any, role: str) -> bool:
    """The chosen primary's slot owns the hold, not a configured alternative it let try."""
    return bool(getattr(ctx, "route_wait_on_primary", False) and role
                and role == (getattr(ctx, "primary_route", None) or {}).get("role"))


def _followed_round_role(ctx: Any) -> str:
    if followed := follows(getattr(ctx, "route_choice", None)): return followed
    ptf = getattr(ctx, "_primary_trial_follows", None)
    return str(ptf[0]) if isinstance(ptf, tuple) and len(ptf) == 2 and ptf[0] else ""
def wait_watch_entry(waiter: Any, role: str, model: str, use_local: bool, *,
                     round_wake: bool = False, after_fallback_walk: bool = False, refused: Any = None, follow_settings: bool = True) -> dict[str, Any]:
    """Watch from entry, the pre-dispatch Safety slot or the saved connection the refused send used."""
    from ouroboros.compatible_profiles import is_acting_forced_call; from ouroboros.model_slots import SAFETY_SLOT_WATCH; from ouroboros.provider_connections import refused_dispatch_account
    ctx, slot_entry = getattr(waiter, "tool_context", None), None
    if round_wake:
        if followed := _followed_round_role(ctx):
            slot_entry = (followed, _slot_role_binding(followed))
    elif follow_settings and _helper_role_follows_settings(waiter, role):
        watch = SAFETY_SLOT_WATCH.get() if role == "safety" else None
        slot_entry = (role, watch.binding if watch else _slot_role_binding(role))
    watch_fb = round_wake and not is_acting_forced_call() and (after_fallback_walk or not (getattr(ctx, "exact_model_route", False) or primary_wait_holds(ctx, role)))
    connection = api_connection_watch_state(model, bool(use_local))
    if connection is not None and (account := refused_dispatch_account(refused, model, bool(use_local))):
        connection = (account, connection[1])
    elif connection is not None and getattr(getattr(refused, "physical_attempt_capture", None), "refused_key", ""):
        connection = ("", False)  # Recheck the payer even if this alias was repaired before wait entry.
    return {"model": str(model or ""), "use_local": bool(use_local), "round_wake": bool(round_wake), "follow_settings": bool(follow_settings),
            "slot_entry": slot_entry, "fallback_entry": _fallback_watch_state() if watch_fb else None,
            "connection_entry": connection}
def wait_watch_change(waiter: Any, state: Mapping[str, Any], *, ignored_slot: tuple = ()) -> Tuple[str, Any]:
    """Observe a moved slot or key; ignore only the binding and fallback connection observed by its own save."""
    from ouroboros.llm_route_options import _fallback_entry_changed, same_route_binding, slot_is_excluded
    if (slot_entry := state.get("slot_entry")) is not None:
        watched_role, entry_binding = slot_entry
        round_wake, ctx = state.get("round_wake"), getattr(waiter, "tool_context", None)
        eligible = (_followed_round_role(ctx) == watched_role if round_wake
                    else _helper_role_follows_settings(waiter, watched_role))
        current = _slot_role_binding(watched_role) if eligible else ()
        if eligible and not slot_is_excluded(watched_role, current, ignored_slot):
            if (current or round_wake) and (not same_route_binding(current, entry_binding) or (round_wake and following_moved(ctx, current[:2]))):
                return ROUTE_MOVED_WAKE, None if round_wake else current
    if _fallback_entry_changed(state, ignored_slot):
        return ROUTE_MOVED_WAKE, None
    if (conn_entry := state.get("connection_entry")) is not None:
        conn_now = api_connection_watch_state(str(state.get("model") or ""), bool(state.get("use_local")))
        if conn_now is not None and ((conn_now[0] and conn_now[0] != conn_entry[0]) or (not conn_entry[1] and conn_now[1])):
            return CONNECTION_UPDATED_WAKE, None
    return "", None
def following_moved(ctx: Any, current: Tuple[str, bool] | None = None, *, reconcile: bool = True) -> bool:
    """Read-only ``round_route`` test, including a Settings move made before the wait took its baseline."""
    from ouroboros.compatible_profiles import _same_route_dest, route_choice_excluded
    if isinstance(ptf := getattr(ctx, "_primary_trial_follows", None), tuple) and len(ptf) == 2 and ptf[0]:
        return (not route_choice_excluded(ctx, str(ptf[0]), reconcile=reconcile)) and not _same_route_dest(current or following_route(str(ptf[0])), ptf[1])
    role = follows(getattr(ctx, "route_choice", None))
    if not role or route_choice_excluded(ctx, role, reconcile=reconcile):
        return False
    acting = (str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False)))
    bound = tuple(getattr(ctx, "_route_binding", None) or acting)
    # With no acting or previously bound model, the wait-entry snapshot is the only baseline.
    live = current or following_route(role)
    return bool(acting[0] or bound[0]) and not (_same_route_dest(live, acting) or _same_route_dest(live, bound))


def note_settings_change(ctx: Any, previous: str, current: str, role: str) -> None:
    """One route-facts notice to the mind: its following route changed in Settings."""
    label = ROLE_LABELS.get(role, role)
    ctx._route_facts_pending = (
        f"[ROUTE FACTS] {label} changed in Settings: {previous} → {current}. This task follows {label}, so this "
        f"call and the next ones run on {current}; the transcript carries over. A route you choose with "
        'switch_model stays yours until switch_model(primary="return").')


def after_fallback(ctx: Any, is_primary: bool) -> dict:
    """The choice after a configured route answered: the primary rejoins its own choice, a chain entry is explicit."""
    return opening_choice(ctx) if is_primary else explicit("fallback")


def restored_choice(ctx: Any, state: Mapping) -> dict:
    """The choice a continuation carries, or the legacy classification of one that carries none."""
    saved = (state.get("route") or {}).get("route_choice")
    if isinstance(saved, dict) and saved.get("kind") in ("following", "explicit"):
        return dict(saved)
    return classify_legacy(ctx, state)


def classify_legacy(ctx: Any, state: Mapping) -> dict:
    """A checkpoint without a choice (D5): explicit when any explicit carrier it holds says so — the task's
    own model, a wait-card override for the primary's role, a fallback fit role, a pending ``switch_model``
    override, or an acting binding other than the primary's; otherwise following its role. A checkpoint with
    no primary and no carrier follows Main, so the oldest resumes do not keep an old route forever."""
    route = state.get("route") if isinstance(state.get("route"), dict) else {}
    primary = route.get("primary_route") if isinstance(route.get("primary_route"), dict) else {}
    overrides = getattr(getattr(ctx, "model_wait_context", None), "overrides", None) or {}
    if str(getattr(ctx, "task_model_override", "") or "").strip():
        return opening_choice(ctx)
    if primary.get("role") and overrides.get(str(primary["role"])):
        return explicit("wait_card")
    if str(state.get("context_model_role") or "").startswith("fallback:"):
        return explicit("fallback")
    if route.get("active_model_override"):
        return explicit("switch_model")
    acting = (str(route.get("active_model") or ""), bool(route.get("active_use_local")))
    if primary.get("model") and acting != (str(primary["model"]), bool(primary.get("use_local"))):
        return explicit("switch_model")
    return following(opening_role(ctx))


def initial_round_route(ctx: Any, llm: Any, initial_effort: str) -> tuple:
    """Keep the opening model, role and locality for recovery and Return, and whether they follow Settings.
    Adopt a fit only for the preferred mode. Unknown routes get one call with no invented window."""
    from ouroboros.model_slots import task_model_role
    from ouroboros.config import get_context_mode

    preferred_mode = get_context_mode()
    context_fit_plan = getattr(ctx, "context_fit_plan", None)
    if (context_fit_plan is not None
            and str(getattr(context_fit_plan, "preferred_mode", "")) == preferred_mode):
        active_context_mode = str(getattr(context_fit_plan, "initial_mode", "") or preferred_mode)
    else:
        active_context_mode = preferred_mode
    model, use_local, ctx.route_choice = open_route(ctx, llm)
    ctx.primary_route = {"model": model, "use_local": use_local, "role": task_model_role(
        {"task_metadata": getattr(ctx, "task_metadata", {})}, context_fit_plan=context_fit_plan)}
    return model, initial_effort, use_local, preferred_mode, active_context_mode, context_fit_plan
