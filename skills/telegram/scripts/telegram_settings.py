"""Private settings authority shared by the Telegram extension and companion."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Optional

import httpx
from starlette.responses import JSONResponse

try:  # Package import from plugin.py.
    from .platform_support import acquire_file_lock, path_is_link_or_reparse, release_file_lock
except ImportError:  # Direct execution from scripts/companion.py.
    from platform_support import acquire_file_lock, path_is_link_or_reparse, release_file_lock


MINIAPP_MARKER_HEADER = "X-Ouroboros-Telegram-MiniApp"
_SETTINGS_NAME = "settings.json"
_LOCK_NAME = ".settings.lock"
_TRUE = frozenset({"on", "true", "1", "yes"})


class _SocksCredentialsFilter(logging.Filter):
    # HTTPcore 1.0 logs the SOCKS auth tuple at DEBUG, before authentication.
    # Redact that single diagnostic without changing transport or logger levels.
    _telegram_proxy_auth_filter = True

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if message.startswith("setup_socks5_connection.started ") and " auth=" in message:
            record.msg = message.split(" auth=", 1)[0] + " auth=***"
            record.args = ()
        return True


_socks_logger = logging.getLogger("httpcore.socks")
if not any(getattr(item, "_telegram_proxy_auth_filter", False) for item in _socks_logger.filters):
    _socks_logger.addFilter(_SocksCredentialsFilter())


class TelegramSettingsError(RuntimeError):
    """A refused read or write of the settings; ``phase`` names the step a write was refused at."""

    phase = ""


def _refused(message: str, phase: str) -> TelegramSettingsError:
    error = TelegramSettingsError(message)
    error.phase = phase
    return error


def _refusal_facts(error: BaseException) -> str:
    """What a refused write met, for a log line: its step, then its cause's class and codes; never a path, a value or
    the cause's own words, which can carry both."""
    cause = error.__cause__
    facts = [f"phase={getattr(error, 'phase', '') or 'unknown'}"]
    if cause is not None:
        facts.append(f"error={type(cause).__name__}")
        for name in ("errno", "winerror"):
            value = getattr(cause, name, None)
            if isinstance(value, int):
                facts.append(f"{name}={value}")
    return " ".join(facts)


def _replace_held_open(error: BaseException) -> bool:
    """The rename onto the settings was refused because another handle held them open without delete sharing, as
    CPython's own ``open`` does: Windows answers ERROR_ACCESS_DENIED (5) or ERROR_SHARING_VIOLATION (32) and the
    reader lets go within moments (``utils.replace_atomic`` waits out the same refusal). POSIX never refuses it."""
    cause = error.__cause__
    return (getattr(error, "phase", "") == "replace" and isinstance(cause, PermissionError)
            and getattr(cause, "winerror", None) in (5, 32))


def _file_identity(path: Path) -> Optional[tuple[int, ...]]:
    """Which file stands at ``path``: () when none, None when it cannot be told: its stat refused, or a volume that
    gives no file ID (``st_ino`` 0; only a non-zero one identifies a file, per ``os.stat_result``), where a later write
    of the same values can keep the time and size too. Every write renames a new file into place
    (``merge_settings_if``), so even a write that stored the same values shows as another file where the volume gives
    each file its own ID."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return ()
    except OSError:
        return None
    return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size) if info.st_ino else None


def _settings_path(state_dir: Path) -> Path:
    root = Path(state_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path_is_link_or_reparse(root) or not root.is_dir():
        raise TelegramSettingsError("Telegram state must be a real directory.")
    root = root.resolve(strict=True)
    path = root / _SETTINGS_NAME
    if path_is_link_or_reparse(path):
        raise TelegramSettingsError("Telegram settings are an unsafe link.")
    return path


def load_settings(state_dir: Path) -> dict[str, Any]:
    path = _settings_path(state_dir)
    try:
        path.stat()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise TelegramSettingsError("Could not read Telegram settings.") from exc
    if not path.is_file():
        raise TelegramSettingsError("Telegram settings are invalid.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TelegramSettingsError("Could not read Telegram settings.") from exc
    except (TypeError, ValueError) as exc:
        raise TelegramSettingsError("Telegram settings are invalid.") from exc
    if not isinstance(value, dict):
        raise TelegramSettingsError("Telegram settings are invalid.")
    return value


def owner_chat_id(state_dir: Path) -> int:
    try:
        value = int(str(load_settings(state_dir).get("TELEGRAM_CHAT_ID") or "").strip())
    except (TypeError, ValueError):
        return 0
    return value if value > 0 else 0


def validate_telegram_proxy(value: Any) -> str | None:
    """Parse the Telegram-only proxy without echoing its possible credentials."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        url = httpx.Proxy(text).url
        valid = (
            url.scheme in ("http", "https", "socks5", "socks5h")
            and bool(url.host)
            and (url.port is not None or url.scheme in ("http", "https"))
            and (url.port is None or 0 < url.port <= 65535)
            and url.raw_path == b"/" and not url.query and not url.fragment
        )
    except Exception:
        valid = False
    if not valid:
        raise ValueError(
            "TELEGRAM_PROXY must be scheme://[user:password@]host[:port] "
            "with scheme http, https, socks5 or socks5h (SOCKS requires a port)."
        )
    return text


def telegram_proxy(state_dir: Path) -> str | None:
    """The same skill-local setting for bridge, notifier and companion APIs."""
    return validate_telegram_proxy(load_settings(state_dir).get("TELEGRAM_PROXY"))


def validate_telegram_api_base(value: Any) -> str:
    """Parse TELEGRAM_API_BASE (self-hosted Bot API server) without credentials.

    Accepts http/https scheme://host[:port] with no path beyond an optional
    trailing slash; anything else is rejected so the token-bearing URL is
    never silently assembled from a malformed base. The returned string is a
    canonical origin (scheme://host[:port]) rebuilt from the parsed URL: no
    fragment/query ever survives, not even an empty "#" delimiter that would
    otherwise swallow the /bot<token>/... suffix during string concatenation.
    """
    text = str(value or "").strip().rstrip("/")
    if not text:
        return "https://api.telegram.org"
    if "#" in text or "?" in text:
        raise ValueError(
            "TELEGRAM_API_BASE must be http(s)://host[:port] with no path, "
            "query, fragment or credentials."
        )
    canonical: Optional[str] = None
    try:
        url = httpx.URL(text)
        valid = (
            url.scheme in ("http", "https")
            and bool(url.host)
            and (url.port is None or 0 < url.port <= 65535)
            and url.raw_path in (b"/", b"")
            and not url.query and not url.fragment
            and not url.username and not url.password
        )
        if valid:
            host = url.host or ""
            # httpx.URL.host returns IPv6 literals WITHOUT brackets; rebuild
            # the origin with them so http://[::1]:8081 round-trips through
            # settings persistence and client revalidation.
            bracketed = f"[{host}]" if ":" in host else host
            origin = f"{url.scheme}://{bracketed}"
            if url.port is not None:
                origin += f":{url.port}"
            canonical = origin
    except Exception:
        valid = False
    if not valid:
        raise ValueError(
            "TELEGRAM_API_BASE must be http(s)://host[:port] with no path, "
            "query, fragment or credentials."
        )
    return canonical or "https://api.telegram.org"


def telegram_api_base(state_dir: Path) -> str:
    """The Bot API base URL setting; defaults to the cloud endpoint."""
    return validate_telegram_api_base(load_settings(state_dir).get("TELEGRAM_API_BASE"))


def validate_telegram_files_dir(value: Any) -> Optional[str]:
    """Parse TELEGRAM_API_FILES_DIR: a native absolute directory path or empty.

    Accepts Unix (``/store``), Windows drive (``C:\\store``) and UNC
    (``\\\\server\\share\\store``) spellings, with optional trailing slashes.
    Only a NUL byte is refused as a character; other characters a filesystem
    forbids pass and simply never match a file at download time. The
    filesystem root of either spelling ("/" or a drive root) is rejected: it
    would make the disk-fallback confinement vacuous (every resolvable path
    lies under it), letting a malicious server response name any readable
    file for exfiltration into the owner chat.
    """
    text = str(value or "").strip()
    if not text:
        return None
    if "\x00" in text:
        raise ValueError(
            "TELEGRAM_API_FILES_DIR must be an absolute directory path "
            "(Unix /path, Windows drive C:\\path, or UNC \\\\server\\share\\path) "
            "in this platform's native spelling."
        )
    # Normalize FIRST and classify the normalized spelling: os.path.normpath is
    # idempotent, so whatever passes once passes unchanged on reload. Spellings
    # are also kept NATIVE to the running platform: on Windows a POSIX path
    # normalizes to a single-backslash root that is neither drive nor UNC and
    # is rejected at save time; on POSIX a Windows drive/UNC spelling would
    # otherwise be treated by pathlib as a relative name and resolved against
    # the working directory instead of the operator's intended absolute
    # location, so it is rejected too (round-6 A1).
    normalized = os.path.normpath(text)
    if os.name == "nt":
        allowed = PureWindowsPath(normalized).is_absolute()
        candidate = PureWindowsPath(normalized)
    else:
        allowed = normalized.startswith("/")
        candidate = PurePosixPath(normalized)
    if not allowed:
        raise ValueError(
            "TELEGRAM_API_FILES_DIR must be an absolute directory path native "
            "to this platform (Unix /path; Windows C:\\path or \\\\server\\share\\path)."
        )
    # Root-level stores are refused on every spelling, including aliases that
    # only normalize down to a root ("/tmp/..", "C:/store/.."): confinement to
    # such a store would be vacuous.
    if len(candidate.parts) <= 1:
        raise ValueError(
            "TELEGRAM_API_FILES_DIR must name a concrete directory, not the filesystem root."
        )
    return normalized


def telegram_files_dir(state_dir: Path) -> Optional[str]:
    """The local server file store; None keeps HTTP-only downloads."""
    return validate_telegram_files_dir(load_settings(state_dir).get("TELEGRAM_API_FILES_DIR"))


def miniapp_enabled(state_dir: Path) -> bool:
    raw = str(load_settings(state_dir).get("TELEGRAM_MINIAPP_ENABLED") or "on").strip().lower()
    return raw in _TRUE


def merge_settings(state_dir: Path, patch: Any, api: Any = None) -> dict[str, Any]:
    """Apply ``patch``, or what it decides from the settings inside their lock (``merge_settings_if``)."""
    return merge_settings_if(state_dir, patch if callable(patch) else lambda _current: patch, api)[1]


def _commit(api: Any, write: Any) -> None:
    """``write`` (the rename) bound to ``api``'s publication: the host refuses it once a reinstall or unload retired it
    (``commit_while_published``), so this publication's handler never writes into its successor's settings."""
    if api is None:  # the companion's direct execution: no publication of its own
        write()
        return
    from ouroboros.extension_plugin_api import StalePublicationError, commit_while_published

    try:
        commit_while_published(api, write)
    except StalePublicationError as exc:
        raise _refused("This Telegram skill was reinstalled meanwhile; nothing was saved.", "publication") from exc


def merge_settings_if(state_dir: Path, decide: Any, api: Any = None) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
    """One conditional write under the settings lock: ``decide(current)`` reads the settings as they stand inside the
    lock and returns the patch to apply, or None to write nothing. Returns (the applied patch or None, the settings).
    With the writer's ``api`` the write lands only while that publication is still the live one (``_commit``)."""
    path = _settings_path(state_dir)
    lock_path = path.with_name(_LOCK_NAME)
    tmp, phase = path.with_name(f".{path.name}.tmp-{os.getpid()}"), "read"
    if path_is_link_or_reparse(lock_path):
        raise _refused("Telegram settings lock is unsafe.", "lock")
    try:
        fd = acquire_file_lock(lock_path, timeout_sec=2.0)
    except Exception as exc:
        raise _refused("Telegram settings are busy.", "lock") from exc
    try:
        current = load_settings(path.parent)
        patch = decide(dict(current))
        if patch is None:
            return None, current
        current.update(patch)
        encoded = json.dumps(current, ensure_ascii=False, indent=2, sort_keys=True)
        phase = "write"
        tmp.write_text(encoded, encoding="utf-8")
        try:
            tmp.chmod(0o600)
        except OSError:
            pass

        def replace() -> None:  # the step a refusal names "replace": this rename and nothing else
            nonlocal phase
            phase = "replace"
            os.replace(tmp, path)

        phase = "publication"
        _commit(api, replace)
        return patch, current
    except TelegramSettingsError as exc:
        exc.phase = exc.phase or phase
        raise
    except OSError as exc:
        raise _refused("Could not persist Telegram settings.", phase) from exc
    finally:
        try:  # before the lock lets in the next write of this process (another thread), which uses this name
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        release_file_lock(fd)


def request_may_change_owner(request: Any) -> bool:
    headers = getattr(request, "headers", {})
    if str(headers.get(MINIAPP_MARKER_HEADER, "")).strip():
        return False
    client = getattr(request, "client", None)
    host = str(getattr(client, "host", "") or "").strip()
    return host in {"127.0.0.1", "::1"}


# The exact keys the declarative Settings form owns: POST accepts only these and
# the GET that hydrates the form returns only non-secret fields. The bot token
# belongs to Settings → Accounts and keys; the proxy is a masked, write-only skill setting.
_SETTINGS_FORM_KEYS = (
    "TELEGRAM_CHAT_ID", "TELEGRAM_MAX_UPDATES_PER_POLL", "TELEGRAM_MIRROR_MODE",
    "TELEGRAM_COMMAND_MODE", "TELEGRAM_SILENT_MODE",
    "TELEGRAM_SUBAGENT_CARDS", "TELEGRAM_MIRROR_PROGRESS", "TELEGRAM_NOTIFY_TASKS",
    "TELEGRAM_NOTIFY_BUDGET", "TELEGRAM_MINIAPP_ENABLED", "TELEGRAM_PROXY",
    "TELEGRAM_API_BASE", "TELEGRAM_API_FILES_DIR",
)

# The setup wizard's one-time link (lib/telegram_pairing.py): its code arrives once, from this server's own post of the
# owner's consent, and is kept only as a digest; the form never shows or sends it. Same form as the wizard mints.
_PAIRING_CODE_FIELD, _PAIRING_DIGEST_KEY = "TELEGRAM_PAIRING_CODE", "TELEGRAM_PAIRING_DIGEST"
_PAIRING_SPENT_KEY = "TELEGRAM_PAIRING_SPENT"  # lib/telegram_pairing.SPENT_KEY
_PAIRING_CODE = re.compile(r"[A-Za-z0-9_-]{22,64}")
_PAIRING_LINK = re.compile(r"[0-9a-f]{64}")


def _pairing_digest(code: Any, stored: dict) -> str | None:
    """The digest a posted code arms, or None: no code, an owner chat already bound (the link was scanned before
    this post, or the owner wrote first where no link waited), or that very link already spent by a binding."""
    code = str(code or "").strip()
    if not _PAIRING_CODE.fullmatch(code) or str(stored.get("TELEGRAM_CHAT_ID") or "").strip():
        return None
    armed = hashlib.sha256(code.encode("utf-8")).hexdigest()
    return None if armed == str(stored.get(_PAIRING_SPENT_KEY) or "").strip() else armed  # a binding spent it


def _owner_decision(payload: dict, code: Any, names_owner: bool, setup: Any):
    """A local Save's write, decided on the settings as they stand inside their lock: the code a setup post arms, and,
    where the owner names the owner chat, the link that spends: the wizard's (``setup``), else the armed one. An
    unverified record or a malformed field names none, and the spent mark that stands is then kept."""
    def decide(current: dict) -> dict:
        patch = dict(payload)
        armed = _pairing_digest(code, current)
        if armed:
            patch[_PAIRING_DIGEST_KEY] = armed
        if names_owner:  # like a binding: neither link becomes a second way in after a later unbind
            patch[_PAIRING_DIGEST_KEY] = ""
            for link in (setup, armed, current.get(_PAIRING_DIGEST_KEY)):
                if isinstance(link, str) and _PAIRING_LINK.fullmatch(link):
                    patch[_PAIRING_SPENT_KEY] = link
                    break
        return patch
    return decide


def _waiting_setup_link(api) -> Optional[str]:
    """The digest of the wizard's link still waiting for this skill (``lib/telegram_pairing.awaited_setup_link``)."""
    try:
        from ..lib.telegram_pairing import awaited_setup_link
    except ImportError:  # direct execution from scripts/companion.py: it never names the owner chat
        return None
    return awaited_setup_link(api)


# A Save whose rename met the settings held open (``_replace_held_open``) writes again after these pauses, each
# attempt under the lock with its own read, decision and publication check, and never sleeps inside either. It writes
# again only over the very file its refused attempt read (``_file_identity`` and contents), so a write that landed
# meanwhile stands, even one of the same values; where that file cannot be told, the Save answers its refusal at once.
_HELD_OPEN_RETRY_SEC = (0.05, 0.1, 0.2, 0.4)


def _log(api: Any, level: str, message: str) -> None:
    write = getattr(api, "log", None)
    if callable(write):
        write(level, message)
    else:  # the companion's direct execution and bare test doubles
        logging.getLogger(__name__).log(logging.INFO if level == "info" else logging.WARNING, message)


def make_settings_save(api, setup_link: Any = None):
    """``setup_link`` reads the wizard's waiting link (default: from the core's record through the skill's lib)."""
    setup_link = setup_link or (lambda: _waiting_setup_link(api))

    async def _settings_save(request):
        if str(getattr(request, "method", "POST") or "POST").upper() == "GET":
            # Hydration read for the Settings form: only the form's own keys
            # that are actually stored, as strings, so the UI shows what is
            # saved instead of the schema's first option.
            try:
                stored = load_settings(Path(api.get_state_dir()))
            except TelegramSettingsError as exc:
                return JSONResponse({"ok": False, "message": str(exc)}, status_code=409)
            values = {key: str(stored[key]) for key in _SETTINGS_FORM_KEYS
                      if key in stored and key != "TELEGRAM_PROXY"}
            if "TELEGRAM_PROXY" in stored:
                values["telegram_proxy_status"] = "Configured" if stored["TELEGRAM_PROXY"] else "Not configured"
            return JSONResponse(values)
        try:
            data = await request.json()
        except (TypeError, ValueError):
            return JSONResponse(
                {"ok": False, "message": "Invalid Telegram settings payload."},
                status_code=400,
            )
        if not isinstance(data, dict):
            return JSONResponse(
                {"ok": False, "message": "Invalid Telegram settings payload."},
                status_code=400,
            )
        payload = {key: data.get(key) for key in _SETTINGS_FORM_KEYS if key in data}
        # Password fields intentionally hydrate empty. An untouched field must
        # preserve its saved value; removal is a separate, explicit form action.
        if data.get("clear_telegram_proxy") is True:
            payload["TELEGRAM_PROXY"] = ""
        elif "TELEGRAM_PROXY" in payload:
            try:
                proxy = validate_telegram_proxy(payload["TELEGRAM_PROXY"])
            except ValueError as exc:
                return JSONResponse({"ok": False, "message": str(exc), "error": str(exc)}, status_code=400)
            if proxy is None:
                payload.pop("TELEGRAM_PROXY")
            else:
                payload["TELEGRAM_PROXY"] = proxy
        # Both are plain text fields hydrated with the saved value: what the form shows is
        # what Save keeps, an emptied field returns to the default (the cloud server, HTTP
        # downloads) and a key absent from the request stays as saved.
        try:
            if "TELEGRAM_API_BASE" in payload:
                raw = str(payload["TELEGRAM_API_BASE"] or "").strip()
                payload["TELEGRAM_API_BASE"] = validate_telegram_api_base(raw) if raw else ""
            if "TELEGRAM_API_FILES_DIR" in payload:
                payload["TELEGRAM_API_FILES_DIR"] = validate_telegram_files_dir(payload["TELEGRAM_API_FILES_DIR"]) or ""
        except ValueError as exc:
            return JSONResponse({"ok": False, "message": str(exc), "error": str(exc)}, status_code=400)
        # The saved values in the form a Save would store them, so a hand-edited spelling of
        # the same server (a trailing slash, the default port) reads as unchanged.
        try:
            stored = load_settings(Path(api.get_state_dir()))
        except TelegramSettingsError:
            stored = {}
        try:
            saved_server = validate_telegram_api_base(stored.get("TELEGRAM_API_BASE"))
        except ValueError:
            saved_server = ""
        try:
            saved_files_dir = validate_telegram_files_dir(stored.get("TELEGRAM_API_FILES_DIR")) or ""
        except ValueError:
            saved_files_dir = None
        local = request_may_change_owner(request)
        owner_ignored, server_ignored = _PAIRING_CODE_FIELD in data and not local, False
        names_owner, setup = local and bool(str(payload.get("TELEGRAM_CHAT_ID") or "").strip()), None
        if names_owner:
            try:
                setup = setup_link()  # before the locked read of the settings: the order a moving code cannot slip
            except Exception:  # noqa: BLE001 — an unreadable record names no link to spend
                setup = None
        if not local:
            if "TELEGRAM_CHAT_ID" in payload:
                payload.pop("TELEGRAM_CHAT_ID", None)
                owner_ignored = True
            # The saved server supplies every update and the sender IDs the owner check
            # trusts, so changing it is owner binding too; an unchanged value passes quietly.
            if "TELEGRAM_API_BASE" in payload:
                server_ignored |= validate_telegram_api_base(payload.pop("TELEGRAM_API_BASE")) != saved_server
            if "TELEGRAM_API_FILES_DIR" in payload:
                server_ignored |= payload.pop("TELEGRAM_API_FILES_DIR") != saved_files_dir
        # A code names who becomes the owner: the local session only, like the chat ID.
        code = data.get(_PAIRING_CODE_FIELD) if local else None
        decide, read, state_dir = _owner_decision(payload, code, names_owner, setup), [], Path(api.get_state_dir())

        def attempt(current: dict) -> dict:
            seen = (_file_identity(_settings_path(state_dir)), current)  # inside the lock, like ``current``
            # Writing again needs the very file the refused attempt read: another tab's Save, a binding, the quiet-mode
            # toggle, the language migration or an edit outside Ouroboros may have written meanwhile, even the same
            # values, or the file may no longer be told.
            if read and seen != read[0]:
                raise _refused("Could not persist Telegram settings.", "recheck")
            read.append(seen)
            return decide(current)

        for pause in (*_HELD_OPEN_RETRY_SEC, None):
            try:
                merge_settings(state_dir, attempt, api)
                break
            except TelegramSettingsError as exc:
                # Only a rename refused while the settings were held open writes again, over a file it can tell again.
                if pause is None or not _replace_held_open(exc) or read[0][0] is None:
                    _log(api, "warning", f"Telegram settings were not saved ({_refusal_facts(exc)}).")
                    return JSONResponse(
                        {"ok": False, "message": str(exc)},
                        status_code=409,
                    )
                _log(api, "info", f"Telegram settings save retries after a refusal ({_refusal_facts(exc)}).")
                await asyncio.sleep(pause)
        message = "Telegram settings saved."
        if "TELEGRAM_PROXY" in payload:
            message += " Saved Telegram proxy: " + ("configured." if payload["TELEGRAM_PROXY"] else "cleared.")
            message += " Disable and re-enable the skill to apply the proxy to all Telegram calls."
        server = validate_telegram_api_base(payload.get("TELEGRAM_API_BASE"))
        if "TELEGRAM_API_BASE" in payload and server != saved_server:
            message += (f" Bot API server: {server}. Telegram calls use it now; polling moves after its"
                        " current long poll or retry wait (up to about a minute). This suits another address"
                        " of the same server; moving the bot to a different server is done with Ouroboros"
                        " quit, as the skill's notes describe.")
        if owner_ignored:
            message += " Owner binding was left unchanged."
        if server_ignored:
            message += (" The Bot API server changes require local access. Open the Telegram skill's settings"
                        " on the computer running Ouroboros.")
        return JSONResponse({"ok": True, "owner_ignored": owner_ignored, "server_ignored": server_ignored,
                             "message": message})
    return _settings_save


class TelegramSettingsObserver:
    """Read-only companion view of this skill's own settings."""

    def __init__(self, state_dir: Path, _core_port: int) -> None:
        self.state_dir = state_dir

    def owner_chat_id(self) -> int:
        return owner_chat_id(self.state_dir)

    def safe_for_exposure(self, owner: int) -> bool:
        settings = load_settings(self.state_dir)
        try:
            current_owner = int(str(settings.get("TELEGRAM_CHAT_ID") or "").strip())
        except (TypeError, ValueError):
            current_owner = 0
        enabled = str(settings.get("TELEGRAM_MINIAPP_ENABLED") or "on").strip().lower() in _TRUE
        return owner > 0 and current_owner == owner and enabled

    def api_base(self) -> str | None:
        """The saved Bot API server; None while it cannot be read or is invalid."""
        try:
            return telegram_api_base(self.state_dir)
        except (TelegramSettingsError, ValueError):
            return None

__all__ = [
    "MINIAPP_MARKER_HEADER",
    "TelegramSettingsError",
    "TelegramSettingsObserver",
    "load_settings",
    "merge_settings",
    "merge_settings_if",
    "make_settings_save",
    "miniapp_enabled",
    "owner_chat_id",
    "request_may_change_owner",
    "telegram_api_base",
    "telegram_files_dir",
    "telegram_proxy",
    "validate_telegram_api_base",
    "validate_telegram_files_dir",
    "validate_telegram_proxy",
]
