"""Opaque skill token helpers for the Host Service API."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from copy import Error as CopyError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ouroboros.tool_access_types import WatchDispatchRefused as WatchDispatchRefused


class SkillToken:
    """Credential wrapper that refuses accidental stringification."""

    _REDACTED = "<SkillToken redacted>"

    def __init__(self, value: str, *, skill: str = "", state_dir: Path | None = None):
        token = str(value or "").strip()
        if not token:
            raise ValueError("SkillToken cannot be empty")
        self._value = token
        self._skill = skill
        self._state_dir = state_dir

    @classmethod
    def from_env(cls, key: str = "HOST_SERVICE_TOKEN") -> "SkillToken":
        return cls(os.environ.get(key, ""))

    def use_in_request(self) -> str:
        """Explicitly reveal the token at an HTTP-auth call site."""
        scoped = watch_host_token(self._state_dir, self._skill) if self._state_dir is not None else ""
        if is_watch_token(self._value) and self._state_dir is not None and scoped != self._value:
            raise WatchDispatchRefused("Watch sign-in has ended.")
        return scoped or self._value

    def __repr__(self) -> str:
        return self._REDACTED

    def __str__(self) -> str:
        return self._REDACTED

    def __format__(self, _format_spec: str) -> str:
        return self._REDACTED

    def __reduce__(self) -> Any:
        raise TypeError("SkillToken cannot be pickled")

    def __reduce_ex__(self, _protocol: int) -> Any:
        raise TypeError("SkillToken cannot be pickled")

    def __copy__(self) -> "SkillToken":
        raise CopyError("SkillToken cannot be copied")

    def __deepcopy__(self, _memo: dict[int, Any]) -> "SkillToken":
        raise CopyError("SkillToken cannot be deep-copied")

    def __getstate__(self) -> dict[str, Any]:
        raise TypeError("SkillToken state is not serializable")


# Only the addressed service/account's non-secret identity and granted scope.
AccountPin = tuple[str, str, tuple[str, ...]]


def sign_in_account_pins(rows: list[dict]) -> dict[str, AccountPin]:
    return {row["key"]: (row.get("connection_id") or "", row["consent"], tuple(sorted(set(row["scope"]))))
            for row in rows}


def implicit_account_from_rows(rows: list[dict]) -> str:
    from ouroboros.oauth_engine import SIGNED_IN, sole_eligible_account

    return sole_eligible_account([row["key"] for row in rows if row.get("state") == SIGNED_IN])


class WatchSettingsChanged(WatchDispatchRefused):
    """The document about to supply values differs from the watch's binding."""


class WatchSignInEnded(WatchDispatchRefused):
    """This read's scoped sign-in has ended."""


class PinnedCallChanged(WatchDispatchRefused):
    """What a pinned call was approved under no longer holds; neither its handler nor its child has started."""


@dataclass(frozen=True, repr=False)
class WatchSettings:
    keys: tuple[str, ...]  # what ``readable_settings_keys`` lets the skill read, in any spelling
    digest: str
    changed: threading.Event = field(default_factory=threading.Event, compare=False)  # its latch, not what was read

    @staticmethod
    def readable(keys, mapping: dict) -> dict:
        """The entries of ``mapping`` under ``keys`` in every spelling: a request reads the key as it spells it, so a
        manifest's ``github_repo`` answers ``get_settings(["GITHUB_REPO"])`` and a spelling saved mid-read counts."""
        names = {str(key).upper() for key in keys}
        return {key: value for key, value in mapping.items() if str(key).upper() in names}

    @staticmethod
    def fingerprint(keys, document: dict) -> str:
        data = json.dumps(WatchSettings.readable(keys, document), sort_keys=True,
                          allow_nan=False, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(data).hexdigest()

    def require(self, document: dict) -> None:
        if self.changed.is_set() or self.fingerprint(self.keys, document) != self.digest:
            self.changed.set()
            raise WatchSettingsChanged("Watch extension settings changed during the read.")


@dataclass(frozen=True, repr=False)
class WatchSignIn:
    root: Path
    skill: str
    content_hash: str
    accounts: dict[str, dict[str, AccountPin]]
    check: Callable[[], None]
    implicit_accounts: dict[str, str] = field(default_factory=dict)
    settings: WatchSettings | None = None
    closed: threading.Event = field(default_factory=threading.Event)
    # What the Host Service told this read's sign-in (``access_lost`` or ``binding_changed``), earliest first; the reader
    # classifies a failed read by it, so a skill's own failure text never hides the owner's next step.
    lost: list[str] = field(default_factory=list)

    def note_lost(self, code: str) -> None:
        if code in ("access_lost", "binding_changed") and code not in self.lost:
            self.lost.append(code)

    def require_current(self) -> None:
        if self.closed.is_set():
            raise WatchSignInEnded("Watch sign-in has ended.")
        if self.settings is not None and self.settings.changed.is_set():
            raise WatchSettingsChanged("Watch extension settings changed during the read.")
        try:
            self.check()
        except WatchDispatchRefused:
            raise
        except Exception:
            raise WatchDispatchRefused("Watch authority could not be verified.") from None
        if self.closed.is_set():
            raise WatchSignInEnded("Watch sign-in has ended.")


_WATCH_PREFIX = "watch."
# Schedule polling and Host Service run in the same host process. The isolated
# child holds an opaque bearer in its env; no account data or authority is filed.
_WATCH_TOKENS: dict[str, WatchSignIn] = {}
_WATCH_LOCK = threading.Lock()
_CURRENT_WATCH: ContextVar[str] = ContextVar("current_watch_skill_token", default="")
# One host-approved call of a skill's own tool (``search_sources``): the settings its recipient was approved under, and
# the host's reading of that whole approval, repeated before the call starts.
_PINNED_SETTINGS: ContextVar[tuple[str, WatchSettings, Callable[[], bool], str] | None] = ContextVar(
    "pinned_skill_settings", default=None)


@contextmanager
def pinned_settings(skill: str, settings: WatchSettings, holds: Callable[[], bool], *, tool_name: str):
    """Within one call ``skill`` reads only the settings this host just checked: any other document refuses its read
    (``WatchSettingsChanged``), in process and in a call's child alike. ``holds`` reads the approval again for
    ``check_pinned_call``. A pin carries no sign-in and no authority."""
    marker = _PINNED_SETTINGS.set((skill, settings, holds, tool_name))
    try:
        yield
    finally:
        _PINNED_SETTINGS.reset(marker)


def has_pinned_settings(skill: str) -> bool:
    pin = _PINNED_SETTINGS.get()
    return pin is not None and pin[0] == skill


def pinned_tool_settings(name: str) -> WatchSettings | None:
    pin = _PINNED_SETTINGS.get()
    return pin[1] if pin is not None and pin[3] == name else None


def check_pinned_call(skill: str) -> None:
    """The dispatcher's last look before a tool of ``skill`` starts, once Safety has answered. Only a pinned call has
    something to look at again."""
    if has_pinned_settings(skill) and not _PINNED_SETTINGS.get()[2]():
        raise PinnedCallChanged("What this call was approved under changed before it could start.")


@contextmanager
def watch_sign_in(scope: WatchSignIn):
    token = _WATCH_PREFIX + secrets.token_urlsafe(32)
    with _WATCH_LOCK:
        _WATCH_TOKENS[token] = scope
    marker = _CURRENT_WATCH.set(token)
    try:
        yield
    finally:
        scope.closed.set()
        with _WATCH_LOCK:
            _WATCH_TOKENS.pop(token, None)
        _CURRENT_WATCH.reset(marker)


def is_watch_token(token: str) -> bool:
    return token.startswith(_WATCH_PREFIX)


def watch_sign_in_scope(token: str) -> WatchSignIn | None:
    with _WATCH_LOCK:
        return _WATCH_TOKENS.get(token)


def _watch_scope(token: str, state_dir: Path, skill: str) -> WatchSignIn:
    scope = watch_sign_in_scope(token)
    if (scope is None or scope.closed.is_set() or scope.skill != skill
            or state_dir != scope.root / "state" / "skills" / skill):
        raise WatchDispatchRefused("Watch sign-in does not authorize this skill.")
    return scope


def watch_settings_scope(state_dir: Path, skill: str) -> WatchSettings | None:
    if token := _CURRENT_WATCH.get():
        return _watch_scope(token, state_dir, skill).settings
    return _PINNED_SETTINGS.get()[1] if has_pinned_settings(skill) else None


def watch_host_token(state_dir: Path, skill: str) -> str:
    """The scoped token wins over the ordinary mint, both before and inside a tool child."""
    if token := _CURRENT_WATCH.get():
        _watch_scope(token, state_dir, skill)
        return token
    if os.environ.get("OUROBOROS_EXTENSION_PROCESS_CHILD") == "1":
        token = os.environ.get("HOST_SERVICE_TOKEN", "")
        if is_watch_token(token):
            return token
    return ""


def in_watch_dispatch() -> bool:
    return bool(_CURRENT_WATCH.get())


def check_watch_dispatch() -> None:
    if token := _CURRENT_WATCH.get():
        scope = watch_sign_in_scope(token)
        if scope is None:
            raise WatchDispatchRefused("Watch dispatch has ended.")
        scope.require_current()


__all__ = ["SkillToken"]
