"""Keep existing tier spelling during the one boot that can return to its old reader."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from collections.abc import Mapping
from pathlib import Path
from re import fullmatch
from threading import Event, Lock

_lock = Lock()
# A serving lifespan owns the observation. Unknown markers allow compatible writes.
_pending: tuple[Path, Event, tuple[str, str] | None] | None = None
CODE = "processing_update_pending"
RETRY = "The update hasn't finished. Your previous processing choice is unchanged. Try again after Update succeeds."
RECOVERY_CODE = "processing_recovery_confirmation_required"
RECOVERY_FIELD = "processing_recovery_token"  # a request field beside the change, never a setting
LATE_ANSWER = "This confirmation no longer matches the update or the change, so nothing was saved. Save the change again."


class ProcessingUpdatePending(RuntimeError):
    code = CODE
    offer: Mapping = {}  # what the refusal's reply adds

    def __init__(self, message: str = RETRY):
        super().__init__(message)


class ProcessingRecoveryOffered(ProcessingUpdatePending):
    """Update may need this very connection to finish: it is saved once the owner has read what that can cost."""

    code = RECOVERY_CODE

    def __init__(self, names, token: str):
        super().__init__("Update hasn't finished, so this connection change needs your confirmation. Nothing was saved.")
        self.offer = {"message": (
            "Update hasn't finished. If it is cancelled or fails, the previous version may apply an earlier Fast or "
            f"Ultrafast choice to {', '.join(names)}, and a paid provider can charge more for that. "
            "Save this change anyway?"), RECOVERY_FIELD: token}


_ROLLBACK_WINDOW = {"pending_boot_smoke", "applying_replace", "rolling_back"}
_ASSISTED_WINDOW = {"materializing_assisted", "assisted_resolution", "committing_assisted"}
_BOUND_TIER_READS = {"bound_tier", "bound_room_tier", "bound_role_tier", "bound_helper_tier", "accepted_bound_tier",
                     "exact_ultrafast"}
_reader_cache: dict[tuple[Path, str], bool] = {}
_MANIFEST = "ouroboros/project_model_capability.json"


def _previous_reader_binds_tiers(repo: Path, revision: str, *, allow_git: bool = True) -> bool:
    from ouroboros.git_observation import read_target_files

    key = (repo, revision)
    with _lock:
        if key in _reader_cache:
            return _reader_cache[key]
    if not allow_git:
        return False  # the marker changed since the pre-lock read, or its result is still unknown

    # The live checkout may have materialized the merge without committing it.
    # Only the previous commit describes what the restored reader understands.
    try:
        blob = read_target_files(repo, revision, (_MANIFEST,))[_MANIFEST]
    except (OSError, RuntimeError):
        return False
    try:
        manifest = json.loads(blob) if blob is not None and len(blob) <= 16_384 else None
    except (ValueError, RecursionError):
        manifest = None
    reads = manifest.get("reads") if (isinstance(manifest, dict)
                                       and type(manifest.get("version")) is int and manifest["version"] == 1) else None
    compatible = isinstance(reads, list) and all(isinstance(word, str) for word in reads) and _BOUND_TIER_READS <= set(reads)
    with _lock:
        if len(_reader_cache) >= 16:
            _reader_cache.pop(next(iter(_reader_cache)))
        _reader_cache[key] = compatible
    return compatible


def _assisted_precommit(transaction: dict, source: str | None) -> bool:
    phase = transaction.get("phase")
    return isinstance(phase, str) and phase in _ASSISTED_WINDOW and not (
        phase == "committing_assisted" and source and source == transaction.get("merge_commit")
        and source != transaction.get("pre_update_sha"))


def _awaiting_rollback_restart(transaction: dict) -> bool:
    return (transaction.get("phase") == "marker_cleanup_retry"
            and transaction.get("gate_blocked_reason") == "rollback_restart_pending")


def _can_restore_old_body(status: str, transaction: dict, source: str | None = None, *, allow_git: bool = True) -> bool:
    if status != "valid":
        return status != "absent"
    phase = transaction.get("phase")
    if not isinstance(phase, str) or not phase:
        return True
    if _awaiting_rollback_restart(transaction):
        # The conflicted tree can have the old HEAD before and after rollback.
        # The handoff is cleared only by the next boot, not by the process that wrote it.
        return True
    if phase in _ASSISTED_WINDOW:
        if source is None:
            from ouroboros.server_process import server_source_baseline

            source = server_source_baseline()
        if not _assisted_precommit(transaction, source):
            return True
        # The executing files can include new writers even with HEAD still at the old commit.
        from supervisor.git_ops import current_repo_dir

        previous = transaction.get("pre_update_sha")
        return not (isinstance(previous, str) and fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", previous)
                    and _previous_reader_binds_tiers(current_repo_dir(), previous, allow_git=allow_git))
    if phase == "gate_blocked":
        from supervisor.update_recovery import ABANDON_INTENT_CLEANUP

        # Boot retries rollback here unless only the abandoned replace intent remains.
        return transaction.get("gate_blocked_reason") != ABANDON_INTENT_CLEANUP
    return phase in _ROLLBACK_WINDOW


def begin(root: Path, owner: Event, status: str, transaction: dict, source: str) -> None:
    phase = transaction.get("phase")
    attempt = transaction.get("attempt_id")
    commit = transaction.get("target_sha" if phase == "applying_replace" else "merge_commit")
    expected = (attempt, commit) if (status == "valid"
                                    and phase in ("pending_boot_smoke", "applying_replace", "committing_assisted")
                                    and attempt and commit and commit == source) else None
    global _pending
    # A resolver can abort and remove the marker without restarting this body.
    # HEAD may never have moved, but this process can still hold mixed imports.
    held = _can_restore_old_body(status, transaction, source)
    with _lock:
        restored = (status == "valid" and _awaiting_rollback_restart(transaction)
                    and bool(source) and source == transaction.get("pre_update_sha"))
        _pending = (Path(root), owner, expected) if held and not restored else None


def confirm(owner: Event | None, result: dict) -> None:
    global _pending
    # Providerless smoke can successfully apply the exact candidate; the model pool is not this witness.
    # Completing the interrupted stash restore can also report that same applied result with a reason.
    if owner is None or result.get("finalized") is not True:
        return
    seen = result.get("observed")
    if not isinstance(seen, dict) or seen.get("outcome") != "applied":
        return
    with _lock:
        if (_pending is not None and _pending[1] is owner and not owner.is_set()
                and _pending[2] == (seen.get("attempt_id"), seen.get("commit"))):
            _pending = None


def read_marker() -> tuple[str, dict]:
    from supervisor.update_merge import read_update_tx_strict

    try:
        return read_update_tx_strict(distinguish_unreadable=True)
    except (OSError, RuntimeError):
        return "unreadable", {}


def preserving(root: Path, *, allow_git: bool = True) -> bool:
    with _lock:
        if _pending is not None and _pending[0] == Path(root):
            return True
    # Workers can save without opening an ASGI lifespan. The same outstanding
    # marker protects their writes; never borrow one from another profile.
    from supervisor.git_ops import current_drive_root

    return Path(root) == current_drive_root() and _can_restore_old_body(*read_marker(), allow_git=allow_git)


_digest_key = secrets.token_bytes(32)
_recoveries: dict[str, str] = {}  # one exact change -> its one-shot token, in this process only


def _digest(value) -> str:
    """Submissions and saved documents hold keys: compare them without keeping, returning or logging either."""
    text = json.dumps(value, sort_keys=True, default=str)
    return hmac.new(_digest_key, text.encode("utf-8"), hashlib.sha256).hexdigest()


class RecoveryRequest:
    """One submission of an owner's connections, with the answer beside it. Settings and setup's Start alone make one:
    no other writer, tool, ``confirmed`` flag or read token stands for this consent."""

    setup_chose_tiers = False  # only Start may supply an explicit role map with its checked snapshot

    def __init__(self, door: str, body: Mapping):
        self.token = body.get(RECOVERY_FIELD)
        self.answered = RECOVERY_FIELD in body  # even blank, it stands only beside the exact question it answers
        self._submission = _digest([door, {key: value for key, value in body.items() if key != RECOVERY_FIELD}])
        self.names: tuple[str, ...] = ()
        self.window: tuple[str, str] | None = None
        self.change = ""

    def bind(self, names, window, *state) -> None:
        """What the locked write found. A second submission has to find exactly the same."""
        from ouroboros.remote_recipients import current_answer

        self.names, self.window = tuple(names), window
        self.change = _digest([self._submission, current_answer(), window, *state])

    def revalidate_window(self, root: Path) -> None:
        """Re-check the bound pre-commit Update window under ``state.lock`` without running Git."""
        if (not (isinstance(self.window, tuple) and len(self.window) == 2
                 and all(isinstance(part, str) and part for part in self.window))
                or _recovery_window(Path(root)) != self.window):
            raise ProcessingUpdatePending(LATE_ANSWER)

    def may_stop(self) -> bool:
        """Read before the settings lock, so only a hint: this save can still end in the question or in a late answer's
        refusal, and its door saves nothing ahead of the write that decides."""
        from ouroboros import config

        return self.answered or _recovery_window(config.DATA_DIR) is not None


def require_recovery_answer(recovery: RecoveryRequest | None) -> None:
    """Asked last, under the settings lock and before any effect: every other check and answer already passed. An
    answer with no question left to it (the Update moved on, the change needs none) never becomes an ordinary save."""
    if recovery is None or not (recovery.change or recovery.answered):
        return
    if not recovery.change:
        raise ProcessingUpdatePending(LATE_ANSWER)
    with _lock:
        token = _recoveries.get(recovery.change)
        if token is not None and token == recovery.token:
            return
        if token is None:
            if len(_recoveries) >= 16:
                _recoveries.pop(next(iter(_recoveries)))
            token = _recoveries[recovery.change] = secrets.token_hex(16)
    raise ProcessingRecoveryOffered(recovery.names, token)


def spend_recovery(recovery: RecoveryRequest | None) -> None:
    """The bytes landed. The same document put back later is asked about again."""
    if recovery is not None:
        with _lock:
            _recoveries.pop(recovery.change, None)


def _recovery_window(root: Path) -> tuple[str, str] | None:
    """``(attempt, previous commit)`` while this profile's assisted Update has not committed and nothing proves that the
    body it would restore reads bound tiers. Read again under each write's settings lock; an unknown fact closes it."""
    from ouroboros.gateway.state import _git_checkout_identity
    from ouroboros.gateway.update_progress import boot_status
    from ouroboros.server_process import server_source_baseline
    from supervisor.git_ops import current_drive_root, current_repo_dir
    from supervisor.update_merge import assisted_recovery_held

    if Path(root) != current_drive_root():
        return None
    status, transaction = read_marker()
    phase, attempt, previous = (transaction.get(key) for key in ("phase", "attempt_id", "pre_update_sha"))
    if (status != "valid" or not all(isinstance(value, str) and value for value in (phase, attempt, previous))
            or phase not in _ASSISTED_WINDOW
            or transaction.get("merge_commit") or transaction.get("postcommit_resume")
            or transaction.get("assisted_recovery_hold") == "orphan_rollback_pending"
            or phase == "committing_assisted" and server_source_baseline() not in ("", previous)):
        return None
    # The commit lands before its marker says so. Until then the checkout still stands on the previous commit.
    repo = current_repo_dir()
    if _git_checkout_identity(repo)[1] != previous or _previous_reader_binds_tiers(repo, previous, allow_git=False):
        return None
    # Boot waiting for a provider is the very fact. Waiting to dispatch, it has one. With neither (a key revoked after
    # dispatch), only a recovery that boot could authorize stays open.
    waiting = boot_status(transaction, {}).get("boot_waiting")
    if waiting != "assisted_provider" and (waiting or assisted_recovery_held(transaction)):
        return None
    return attempt, previous


def require_ready(root: Path, *, accelerated: bool) -> None:
    if accelerated and preserving(Path(root)):
        raise ProcessingUpdatePending()


def check_disk_change(before: dict, after: dict, *, confirmation: bool = False) -> None:
    """Only called with the locked raw document when the boot can still roll back."""
    from ouroboros.model_slots import role_tier_document
    from ouroboros.remote_placement import agent_fast_choices

    chat = "OUROBOROS_MAIN_CHAT_PROCESSING"
    prior = role_tier_document(role_tier_document(before), for_disk=True).get("_role_acceleration", {})
    chosen = after.get("_role_acceleration", {})
    # An unchanged declaration can still disappear from the old reader when its spelling changes.
    literal = role_tier_document({**before, "_role_acceleration": {}}, for_disk=True).get("_role_acceleration", {})
    old_agents = agent_fast_choices(before)
    if (confirmation or (after.get(chat) != before.get(chat)
                         and str(after.get(chat) or "").partition("@")[0] in ("fast", "ultrafast"))
            or any(key in literal or prior.get(key) != value for key, value in chosen.items())
            or any(old_agents.get(key) != value for key, value in agent_fast_choices(after).items())):
        raise ProcessingUpdatePending()


def defer_work_model(root: Path, action: str, media_only: bool, primary, change):
    """The reader being restored still takes a flat tier on the work's newly saved lead."""
    if action not in {"set", "follow", "keep"} or media_only or not preserving(root):
        return change

    from ouroboros import route_choice
    from ouroboros.provider_models import same_payment_source

    @route_choice.live_route_scope()
    def compatible(row: Mapping):
        processing = (row.get("metadata") or {}).get("processing")
        incoming = change(row)
        # A flat tier in the restored body has neither a payer nor an exact destination witness.
        if (isinstance(processing, dict) and processing.get("tier") in ("fast", "ultrafast")
                and not processing.keys() & {"route", "chosen_on"}):
            previous = primary(row)
            chosen = incoming["metadata"]["lead"]
            source = (previous["model"], previous["use_local"])
            target = tuple(route_choice.following_route("main")) if action == "follow" else (chosen["model"], chosen["use_local"])
            old_lead = route_choice.lead_snapshot((row.get("metadata") or {}).get("lead"))
            was_following = old_lead["source"] == "main" if old_lead else not (row.get("metadata") or {}).get("model")
            changed = (source != target or was_following != (action == "follow")) if processing["tier"] == "ultrafast" else (
                not same_payment_source(source, target))
            if changed:
                raise ProcessingUpdatePending()
        return incoming

    return compatible


def defer_new_work_choice(root: Path, tier: str, change):
    """Observe the profile before SQLite. The transform does not run on a receipt replay."""
    from ouroboros.model_slots import ACCELERATED_TIERS

    if tier not in ACCELERATED_TIERS or not preserving(root):
        return change

    def refused(_row):
        raise ProcessingUpdatePending()

    return refused


def before_tier_fill(stored: dict, prepared: dict) -> dict:
    """Undo only the reader's fill on a copy. The writer keeps the expanded choices for proofs and receipts."""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY, PROCESSING_PREFERENCE_KEY, role_tier_document

    saved = role_tier_document(stored)
    result = dict(prepared)
    for key in (PROCESSING_PREFERENCE_KEY, MODEL_PROCESSING_PREFERENCES_KEY, "OUROBOROS_MAIN_CHAT_PROCESSING"):
        if key in saved:
            result[key] = saved[key]
        else:
            result.pop(key, None)
    return result


def unchanged_legacy_tiers(stored: dict, prepared: dict, *, choices: set[str], environ,
                           recovery: RecoveryRequest | None = None) -> frozenset[str]:
    """Storage only: never grant Fast. Do not keep an old spelling if this save changed its destination, unless
    ``recovery`` may ask for it (``_recovery_window``): it then stays and ``require_recovery_answer`` decides."""
    from ouroboros import config
    from ouroboros.composer_cognition import chat_route, main_chat_saved, ordinary_model_choice
    from ouroboros.model_slots import (MODEL_ACCOUNTS_KEY, MODEL_PROCESSING_PREFERENCES_KEY as tiers, MODEL_ROLE_SETTINGS,
                                       PROCESSING_PREFERENCE_KEY, _configured_option_route, _parse_model_list,
                                       _whole_tier_map, chat_takes_retired_processing, model_role_option,
                                       retained_processing_pair, role_tier_document)
    from ouroboros.provider_connections import _saved_fields
    from ouroboros.provider_models import PROVIDER_KINDS, connection_id, parse_model_route
    from ouroboros.remote_placement import _assignments, processing_recipient, processing_recipients
    from ouroboros.remote_recipients import _effective
    from ouroboros.safety_config import SAFETY_RECHECK_ACCOUNT_KEY
    from ouroboros.settings_integrity import settings_read_environ

    def fact(role, view):
        chat = main_chat_saved(view)[0] if role == "main_chat" else None
        model, local = chat_route(view, chat) if chat is not None else _configured_option_route(role, view)
        route = parse_model_route(model, use_local=local)
        if route.kind in PROVIDER_KINDS:
            payer = _saved_fields(view, route)
        elif route.kind == "claudexor":
            pin = (view.get(SAFETY_RECHECK_ACCOUNT_KEY) if role == "safety_recheck" else
                   "" if chat is not None and ordinary_model_choice(chat)["kind"] == "model" else
                   model_role_option(MODEL_ACCOUNTS_KEY, "main" if role == "main_chat" else role,
                                     model=model, use_local=local, settings=view))
            payer = (processing_recipient(route.connection, view) if route.connection else "",
                     pin or "")
        else:
            payer = None
        return model, local, payer

    window = _recovery_window(config.DATA_DIR) if recovery is not None else None
    with settings_read_environ(environ):
        before, after = _effective(stored, present=bool(stored)), _effective(prepared)
        # An existing room or work can name any configured payer, not just one in Main or the roster.
        old_api, old_engines = _api_payers(before), processing_recipients(before)
        payers = _api_payers(after)
        exposed = [(f"{connection_id(*key)}::", False) for key, facts in payers.items() if old_api.get(key) != facts]
        if (exposed and window is None
                or any(digest and old_engines.get(name) != digest for name, digest in processing_recipients(after).items())):
            raise ProcessingUpdatePending()
        length = max(len(_parse_model_list(view.get(MODEL_ROLE_SETTINGS["fallback"]))) for view in (before, after))
        roles = (set(MODEL_ROLE_SETTINGS) - {"fallback"}) | {"main_chat", "safety_recheck"}
        roles.update(f"fallback:{i}" for i in range(length))
        # Flat tiers on existing work may follow Main or its fallback chain. Do not scan the work store.
        primary = [fact("main", view) for view in (before, after)]
        fallbacks = [[fact(f"fallback:{i}", view) for i in range(length)] for view in (before, after)]
        # A surviving model and account must be one the old reader already used, even on the same connection.
        # Dropping a route or closing a connection is not a new destination.
        moved = [primary[1]] if primary[1][0] and _exposes_new_target(primary[0], primary[1], after) else []
        moved += [new for new in fallbacks[1] if new[0] and all(_exposes_new_target(old, new, after) for old in fallbacks[0])]
        if moved and window is None:
            raise ProcessingUpdatePending()
        agents = _assignments(before), _assignments(after)
        _guard_agent_payers(*agents, before, after)
        def keep(role):
            old, new = fact(role, before), fact(role, after)
            return old == new or (old[:2] == new[:2] and not _exposes_new_target(old, new, after))

        kept = {role for role in roles - choices if keep(role)}
        same_map = before.get(tiers) == after.get(tiers)
        # A whole map consumes the retired key on read. A retained key can still fill a concrete Main chat.
        # In the latter case the authored rows must also match: a whole replacement can look just like the fill.
        chat = "OUROBOROS_MAIN_CHAT_PROCESSING"
        legacy = {"legacy"}
        saved = role_tier_document(stored)
        if _whole_tier_map(saved):
            echo = (_whole_tier_map(prepared) and prepared[tiers] == before[tiers]
                    and str(saved.get(PROCESSING_PREFERENCE_KEY)).strip().lower() in {"fast", "economy", "standard"})
        else:
            retained = retained_processing_pair(saved)
            echo = (retained and chat_takes_retired_processing(saved)
                    and retained == prepared.get(chat) == retained_processing_pair(prepared)
                    and config.normalize_settings_raw(saved).get(tiers) == prepared.get(tiers))
        if same_map and not choices and echo and before.get(chat) == after.get(chat):
            # Re-read the old spelling on the proposed routes too: a new slot could inherit the tier.
            original = before_tier_fill(stored, prepared)
            projected = _effective(original)
            if all(projected.get(key) == after.get(key) for key in (tiers, chat)):
                prepared = original
                legacy.add("legacy_fill")
        if kept == roles and same_map:
            kept.update(legacy)
        if window is not None:
            # A role this save moves or re-keys matters only for the old Fast that its new spelling would hide.
            spelled = roles - choices | (legacy if same_map and not choices else set())
            hidden, still = (role_tier_document(prepared, for_disk=True, legacy=stored, keep=names).get("_role_acceleration", {})
                             for names in (kept, spelled))
            moved += [fact(role, after) for role in sorted(roles - kept) if {role, "legacy"} & (hidden.keys() - still.keys())]
            exposed += [route[:2] for route in moved if route[0]]
            if exposed:
                reset_main = primary[0] != primary[1] and _setup_recovery_resets_main(recovery, before, after)
                if _edits_tiers(stored, prepared, environ, lambda role: fact(role, before)[:2] != fact(role, after)[:2],
                                *agents, reset_main=reset_main):
                    raise ProcessingUpdatePending()
                recovery.bind(dict.fromkeys(_destination(*route, after) for route in exposed), window, stored,
                              sorted(payers.items()), [(role, fact(role, after)) for role in sorted(roles)])
                return frozenset(spelled)
        return frozenset(kept)


def _setup_recovery_resets_main(recovery: RecoveryRequest, before: dict, after: dict) -> bool:
    """The wizard may need to end Main's Ultrafast to connect its first usable provider in this Update."""
    from ouroboros.gateway.owner_effort import _main_tier
    from ouroboros.server_runtime import has_startup_ready_provider

    return (recovery.setup_chose_tiers and _main_tier(before) == "ultrafast" and not _main_tier(after)
            and not has_startup_ready_provider(before) and has_startup_ready_provider(after))


def _edits_tiers(stored: Mapping, prepared: Mapping, environ, moved, before_rows, after_rows, *, reset_main=False) -> bool:
    """Do not buy acceleration through recovery; the providerless wizard may explicitly clear Main's Ultrafast."""
    from ouroboros.model_slots import (MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY,
                                       _whole_tier_map, normalize_model_role_options, retained_processing_pair,
                                       role_tier_document)
    from ouroboros.safety_config import SAFETY_RECHECK_PROCESSING_KEY as second
    from ouroboros.settings_launch_inputs import has_role_map_layer

    def declared(document):
        """Each role's own word, without the fill that the retired common tier lends it."""
        words = normalize_model_role_options(tiers, document.get(tiers))[0]
        if tiers not in document or has_role_map_layer(document, tiers):
            words = normalize_model_role_options(tiers, environ.get(tiers))[0] | words
        chain = {f"fallback:{i}": word for i, word in enumerate(words.pop("fallback", []))}
        return {**words, **chain, "safety_recheck": str(document.get(second, environ.get(second)) or "").strip().lower()}

    saved = role_tier_document(stored)
    if reset_main and PROCESSING_PREFERENCE_KEY in saved and _whole_tier_map(saved) and _whole_tier_map(prepared):
        # Start posts the other rows as the reader migrated them before the owner cleared Main.
        from ouroboros.config import normalize_settings_raw

        saved = normalize_settings_raw(saved)
    was, now = declared(saved), declared(prepared)
    if retained_processing_pair(saved) != retained_processing_pair(prepared) or any(
            (old := was.get(role) or "") != (new := now.get(role) or "")
            and not (not reset_main and old == "fast" and not new and moved(role)
                     or reset_main and role == "main" and old == "ultrafast" and not new)
            for role in was.keys() | now.keys()):
        return True
    for key in before_rows.keys() | after_rows.keys():
        pair = [entry for entry in (before_rows.get(key), after_rows.get(key)) if entry]
        if len(pair) == 2 and pair[0] == pair[1]:
            continue
        if any(entry.fast or entry.row.processing_preference == "fast" for entry in pair) or len(
                {entry.row.processing_preference for entry in pair}) == 2:
            return True
    return False


def _destination(model: str, local: bool, view: Mapping) -> str:
    """The owner's own name for where a route pays, never an account, an address or a saved value."""
    from ouroboros.provider_connections import connection_display, connection_rows
    from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_KINDS, parse_model_route

    route = parse_model_route(model, use_local=local)
    if route.kind in PROVIDER_KINDS:
        return connection_display(route.kind, route.connection, connection_rows(view.get(CONNECTIONS_KEY)))
    if route.local:
        return "the local model"
    engine = f" on {route.connection}" if route.connection else ""
    return f"{route.model.partition('=')[0].strip().capitalize()} subscription{engine}"


def _api_payers(view: Mapping) -> dict:
    from ouroboros.provider_connections import connection_configured, connection_routes, connection_rows, _saved_fields
    from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_CREDENTIAL_GROUPS

    rows = connection_rows(view.get(CONNECTIONS_KEY))
    return {(route.kind, route.connection): (_saved_fields(view, route),
             tuple((key, view.get(key)) for key in sorted(PROVIDER_CREDENTIAL_GROUPS[route.kind])) if not route.connection else ())
            for route in connection_routes(rows) if connection_configured(route, view.get, rows)}


def _exposes_new_target(previous, chosen, document) -> bool:
    from ouroboros.provider_connections import connection_configured, connection_rows
    from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_KINDS, parse_model_route
    from ouroboros.remote_placement import processing_recipient

    if previous == chosen:
        return False
    model, local, _payer = chosen
    route = parse_model_route(model, use_local=local)
    if route.kind in PROVIDER_KINDS:
        return connection_configured(route, document.get, connection_rows(document.get(CONNECTIONS_KEY)))
    if route.kind == "claudexor" and route.connection:
        return bool(processing_recipient(route.connection, document))
    return True


def _guard_agent_payers(before_rows, after_rows, before: dict, after: dict) -> None:
    """A restored reader would apply a bare Fast without checking the payer: no such row is new or moves.
    New access behind a row that stays where it was belongs to its connection (``_api_payers``)."""
    from ouroboros.provider_models import PROVIDER_KINDS, parse_model_route, payment_source
    from ouroboros.remote_placement import agent_payment_route, assignment_facets, processing_recipient

    def payer(entry, document, *, review, usable=True):
        model, local = agent_payment_route(entry.row, document)
        route = parse_model_route(model, use_local=local)
        placed = assignment_facets(entry.row.subagent_id, entry.row.route, document, review=review)
        if placed is None:
            return None  # placement already refuses a malformed assignment
        engine = placed.get("engine", route.connection if route.kind == "claudexor" else "")
        recipient = processing_recipient(engine, document) if engine else ""
        if usable and (engine and not recipient or route.kind in PROVIDER_KINDS
                       and not _exposes_new_target(None, (model, local, None), document)):
            return None
        return (entry.row.route.kind, payment_source(model, local), engine, recipient,
                placed.get("credential_profile_id", entry.row.route.credential_profile_id or ""))

    for key, new in after_rows.items():
        if new.fast or new.row.processing_preference != "fast":
            continue
        old = before_rows.get(key)
        if not old or old.fast or old.row.processing_preference != "fast":
            raise ProcessingUpdatePending()
        for review in (False, True):
            current = payer(new, after, review=review)
            if current is not None and current != payer(old, before, review=review, usable=False):
                raise ProcessingUpdatePending()
