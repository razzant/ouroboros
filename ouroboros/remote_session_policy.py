"""How long a new remote session may go without hearing from this computer, per trusted engine.

A remote session's engine stops it once this computer has been silent for its period (``remote_deadline``:
run-deadline/1, renewed while the computer is heard). The default is ``remote_deadline.PERIOD_SEC`` (15 min). The
owner may choose 1, 2 or 4 hours for one trusted engine; ``OUROBOROS_ENGINE_SILENT_PERIODS`` keeps that choice as
disk-only JSON text ``{name: {period_sec, subject: {ssh_host, engine_home, store, principal}}}`` bound to the subject
trusted when it was made. The key sits beside the rows and the trust map, which an older body reads strictly, so an
older body never sees it and its sessions keep the default.

A subject is the engine's row as the loader reads it with this installation's own launch inputs, and the trust its
settings document saved: a trust map in the environment never stands in, since trust is the owner's saved proof
(``remote_engines.bind_saved_trust``) and a choice names that value's read token. One endpoint writes the key
(``POST /api/engine-connections/{name}/silent-period``, under the settings writer's lock). Every settings write prunes
it in the same write (``prune_silent_periods``, called by ``config.prepare_settings_for_persist``): a choice survives
only while its engine stays trusted with the same subject, so losing trust, re-pointing or deleting the row, or a
Reset of either key drops it, and a later trust starts from the default. A start reads the document as it is now
(``silent_period_sec``), never a task's snapshot or a pinned route view, and a changed choice applies to the next
start only.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

SILENT_PERIODS_KEY = "OUROBOROS_ENGINE_SILENT_PERIODS"
LONGER_PERIODS = (3600, 7200, 14400)  # the choices that are stored; the default is the absence of an entry
_SUBJECT = ("ssh_host", "engine_home", "store", "principal")
Subject = Tuple[str, str, str, str]


def default_period_sec() -> int:
    from ouroboros.remote_deadline import PERIOD_SEC

    return PERIOD_SEC


def period_choices() -> Tuple[int, ...]:
    """Every period the owner may choose: the default, then the stored overrides."""
    return (default_period_sec(), *LONGER_PERIODS)


def _entries(raw: Any) -> Dict[str, Tuple[int, Subject]]:
    """``{name: (period_sec, subject)}`` of a saved value; a value with any malformed entry grants none."""
    from ouroboros.remote_engines import CONNECTION_NAME

    if isinstance(raw, str):
        try:
            raw = json.loads(raw or "{}")
        except (ValueError, RecursionError):
            return {}
    if not isinstance(raw, dict):
        return {}
    out = {}
    for name, entry in raw.items():
        if not (isinstance(name, str) and CONNECTION_NAME.fullmatch(name) and isinstance(entry, dict)
                and set(entry) == {"period_sec", "subject"} and type(entry["period_sec"]) is int
                and entry["period_sec"] in LONGER_PERIODS and isinstance(subject := entry["subject"], dict)
                and set(subject) == set(_SUBJECT) and all(isinstance(subject[key], str) and subject[key]
                                                          for key in _SUBJECT)):
            return {}
        out[name] = (entry["period_sec"], tuple(subject[key] for key in _SUBJECT))
    return out


def _text(entries: Mapping[str, Tuple[int, Subject]]) -> str:
    return json.dumps({name: {"period_sec": period, "subject": dict(zip(_SUBJECT, subject))}
                       for name, (period, subject) in entries.items()}, sort_keys=True, separators=(",", ":"))


def trusted_subjects(settings: Mapping[str, Any]) -> Dict[str, Subject]:
    """Each engine ``settings`` trusts: its SSH address, its engine home and the store and principal its trust is
    bound to, as ``remote_engines.engine_connection`` resolves them."""
    from ouroboros.remote_engines import engine_connection_rows

    return {row["name"]: subject for row in engine_connection_rows(settings) if (subject := _trusted_subject(row))}


def _trusted_subject(row: Mapping[str, Any]) -> Optional[Subject]:
    from ouroboros.remote_engines import DEFAULT_ENGINE_HOME, trust_store

    if store := trust_store(row):
        return (row["ssh_host"], row.get("engine_home") or DEFAULT_ENGINE_HOME, store, row["trusted_principal"])
    return None


def saved_engine_rows(document: Mapping[str, Any], effective: Mapping[str, Any]) -> list[dict]:
    """Rows from the loader view used for read tokens, attaching only trust that the same document saved."""
    from ouroboros.remote_engines import ENGINE_CONNECTIONS_KEY, TRUST_KEY, engine_connection_rows

    return engine_connection_rows({ENGINE_CONNECTIONS_KEY: effective.get(ENGINE_CONNECTIONS_KEY),
                                   TRUST_KEY: document.get(TRUST_KEY)})


def _launch_inputs() -> dict:
    """This installation's own launch inputs (``settings_integrity.process_settings_environ``) without a trust map."""
    from ouroboros.remote_engines import TRUST_KEY
    from ouroboros.settings_integrity import process_settings_environ

    environ = process_settings_environ()
    environ.pop(TRUST_KEY, None)
    return environ


def _subjects(document: Optional[Mapping[str, Any]], environ: Mapping[str, str]) -> Dict[str, Subject]:
    """What a saved settings document trusts, read with ``environ`` (``_launch_inputs``)."""
    if not isinstance(document, Mapping):
        return {}
    from ouroboros import config
    from ouroboros.settings_integrity import settings_read_environ

    with settings_read_environ(environ):
        return trusted_subjects(config.settings_of_document(dict(document)))


def engine_silent_periods(document: Mapping[str, Any], *, effective: Optional[Mapping[str, Any]] = None) -> Dict[str, int]:
    """``{name: seconds}`` a new session gets on each engine a saved settings ``document`` trusts."""
    entries, default = _entries(document.get(SILENT_PERIODS_KEY)), default_period_sec()
    subjects = (_subjects(document, _launch_inputs()) if effective is None else
                {row["name"]: subject for row in saved_engine_rows(document, effective) if (subject := _trusted_subject(row))})
    return {name: entries[name][0] if entries.get(name, (0, None))[1] == subject else default
            for name, subject in subjects.items()}


def shown_silent_periods(shown: dict, document: Optional[Mapping[str, Any]],
                         effective: Mapping[str, Any]) -> Optional[Dict[str, int]]:
    """The saved periods of this same read; strip raw bindings. Unknown is distinct from no saved trust."""
    shown.pop(SILENT_PERIODS_KEY, None)
    if document is None:
        return None
    try:
        return engine_silent_periods(document, effective=effective)
    except Exception:
        log.warning("Engine silent periods could not be shown", exc_info=True)
        return None


def chosen_silent_periods(document: Mapping[str, Any], row: Mapping[str, Any], period_sec: int) -> Optional[str]:
    """The key's text for one of ``saved_engine_rows``; ``None`` when unchanged, ``LookupError`` without saved trust."""
    name, subject = row["name"], _trusted_subject(row)
    if subject is None:
        raise LookupError(name)
    chosen = dict(_entries(document.get(SILENT_PERIODS_KEY)))
    chosen.pop(name, None)
    if period_sec != default_period_sec():
        chosen[name] = (period_sec, subject)
    text = _text(chosen)
    return None if text == (document.get(SILENT_PERIODS_KEY) or "{}") else text


def kept_silent_period(prepared: Mapping[str, Any], name: str, text: Optional[str]) -> bool:
    """Did persistence keep this engine's choice (absent for the default) through pruning?"""
    return _entries(prepared.get(SILENT_PERIODS_KEY)).get(name) == _entries(text).get(name)


def prune_silent_periods(document: dict, stored: Optional[Mapping[str, Any]], unset: Sequence[str] = ()) -> dict:
    """``document`` (a write replacing ``stored``) keeping only the choices whose engine both trust with the subject
    the choice was made for, both read with one sample of the launch inputs. A write that resets the rows or the
    trust (names it in ``unset`` or leaves a saved one out) keeps none, whatever a launch input would show in its
    place. Without a choice to keep, nothing is read; a malformed value grants nothing and stays."""
    entries = _entries(document.get(SILENT_PERIODS_KEY))
    if not entries:
        return document
    from ouroboros.remote_engines import ENGINE_CONNECTIONS_KEY, TRUST_KEY

    kept: Dict[str, Tuple[int, Subject]] = {}
    if isinstance(stored, Mapping) and not any(key in unset or (key in stored and key not in document)
                                               for key in (ENGINE_CONNECTIONS_KEY, TRUST_KEY)):
        environ = _launch_inputs()
        before, after = _subjects(stored, environ), _subjects(document, environ)
        kept = {name: entry for name, entry in entries.items() if before.get(name) == entry[1] == after.get(name)}
    return document if kept == entries else {**document, SILENT_PERIODS_KEY: _text(kept)}


def _live_session_document() -> Optional[dict]:
    """Read the current document once, with the loader's strict read and torn-write recovery."""
    from ouroboros import config
    from ouroboros.settings_integrity import read_settings_json_strict

    return read_settings_json_strict(config.SETTINGS_PATH, behind_writer=True)


def live_session_settings() -> Tuple[dict, Optional[dict]]:
    """One strict read: the established admission view and, separately, its saved document for the period."""
    from ouroboros import config
    from ouroboros.remote_engines import _AdmissionRefusal
    from ouroboros.settings_integrity import (SettingsDocumentUnknown, SettingsIntegrityError, settings_read_environ,
                                              skill_environ)

    try:
        document = _live_session_document()
        with settings_read_environ(skill_environ()):  # the same launch inputs as skill_settings(strict=True)
            return config.settings_of_document(document, present=document is not None), document
    except (SettingsDocumentUnknown, SettingsIntegrityError, RecursionError) as exc:
        raise _AdmissionRefusal("remote_engine_settings_unreadable", "Engine settings could not be read.") from exc


def _session_binding(engine_ref: Any) -> Optional[Tuple[str, Subject]]:
    if not isinstance(engine_ref, Mapping) or not isinstance(name := engine_ref.get("connection"), str):
        return None
    subject = tuple(engine_ref.get(key) for key in _SUBJECT)
    return (name, subject) if all(isinstance(part, str) and part for part in subject) else None


def _bound_period(binding: Optional[Tuple[str, Subject]], document: Optional[Mapping[str, Any]]) -> int:
    default = default_period_sec()
    if binding is None or document is None or not isinstance(raw := document.get(SILENT_PERIODS_KEY), str):
        return default
    name, subject = binding
    period, chosen_for = _entries(raw).get(name, (default, None))
    return period if chosen_for == subject == _subjects(document, _launch_inputs()).get(name) else default


def posting_period_sec(engine_ref: Any, admit) -> int:
    """After the posting phase lands, admit the recipient and read its period from the same document."""
    settings, document = live_session_settings()
    admit(settings=settings)
    return _bound_period(_session_binding(engine_ref), document)


def silent_period_sec(engine_ref: Optional[Mapping[str, Any]]) -> int:
    """Capture the engine's saved choice for this exact trusted binding; an unreadable choice leaves the default."""
    if binding := _session_binding(engine_ref):
        try:
            return _bound_period(binding, _live_session_document())
        except Exception:
            log.warning("Engine silent periods unreadable; a new session keeps the default", exc_info=True)
    return default_period_sec()


__all__ = ["LONGER_PERIODS", "SILENT_PERIODS_KEY", "chosen_silent_periods", "default_period_sec", "kept_silent_period",
           "engine_silent_periods", "live_session_settings", "period_choices", "posting_period_sec",
           "prune_silent_periods", "saved_engine_rows", "shown_silent_periods",
           "silent_period_sec", "trusted_subjects"]
