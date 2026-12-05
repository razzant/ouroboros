"""Native macOS WKDownload + modeless NSSavePanel support for the unbridged remote WKWebView.

Permits only individual, natively verified user-initiated downloads from the selected
remote server: same-origin task result files (``/api/tasks/<task_id>/artifacts/<name>``)
or locally generated same-origin share ``blob:<origin>/<id>`` payloads.

Invariants:
- Modeless ``NSSavePanel.beginWithCompletionHandler_`` keeps ``Local Panic`` clickable.
- Never unlinks, replaces, or overwrites an existing path (including dangling symlinks);
  if a path already exists, visibly says ``Choose a new filename.`` and cancels.
- Requires native macOS 15.2+ ``WKDownload.isUserInitiated`` and ``originatingFrame``
  before offering the chooser; fails closed with a visible reason otherwise.
- Reuses ``launcher_remote_view._wk_completion``, adds no JS bridge or host file API,
  never auto-opens files, and blocks cross-server redirects, credentials, and browser fallback.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ouroboros.launcher_remote_policy import (
    decide_auth_challenge,
    format_origin,
    parse_origin_key,
    sanitize_url_for_log,
)

log = logging.getLogger("launcher.remote_download")

WK_NAV_ACTION_CANCEL, WK_NAV_ACTION_ALLOW, WK_NAV_ACTION_DOWNLOAD = 0, 1, 2
WK_NAV_RESPONSE_CANCEL, WK_NAV_RESPONSE_ALLOW, WK_NAV_RESPONSE_DOWNLOAD = 0, 1, 2
WK_DOWNLOAD_REDIRECT_CANCEL, WK_DOWNLOAD_REDIRECT_ALLOW = 0, 1
NS_MODAL_RESPONSE_OK = 1
MAX_DOWNLOAD_REDIRECTS = 5

_MAX_FILENAME_LENGTH = 180
_MAX_PRESERVED_SUFFIX = 16
_NS_URL_ERROR_CANCELLED = -999
_HANDOFF_GRACE_SEC = 5.0
_UNSET = object()

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_UNSAFE_NAME_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_WHITESPACE_RE = re.compile(r"\s+")

_download_classes: dict[str, Any] = {}


def is_task_result_path(raw_path: Any) -> bool:
    """True only for canonical task result routes ``/api/tasks/<task_id>/artifacts/<name>``."""
    parts = str(raw_path or "").split("/")
    if len(parts) != 6 or parts[0] != "" or parts[1] != "api" or parts[2] != "tasks" or parts[4] != "artifacts":
        return False
    task_id = urllib.parse.unquote(parts[3])
    name = urllib.parse.unquote(parts[5])
    if not _TASK_ID_RE.match(task_id) or not name or name in (".", "..") or name.startswith("."):
        return False
    return "/" not in name and "\\" not in name and "\x00" not in name and not any(0xD800 <= ord(c) <= 0xDFFF for c in name)


def parse_blob_origin_key(raw_url: Any) -> Optional[tuple[str, str, int]]:
    """Canonical ``(scheme, host, port)`` for a same-origin ``blob:http(s)://.../<id>`` URL."""
    text = str(raw_url or "").strip()
    if len(text) < 6 or text[:5].lower() != "blob:" or any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in text):
        return None
    inner = text[5:]
    if inner.startswith("//"):
        return None
    origin_key = parse_origin_key(inner)
    if origin_key is None:
        return None
    try:
        parsed = urllib.parse.urlsplit(inner)
    except ValueError:
        return None
    return origin_key if (parsed.path and parsed.path.startswith("/") and parsed.path.strip("/")) else None


def classify_download_url(allowed_origin_key: tuple[str, str, int], raw_url: Any) -> dict[str, Any]:
    """Allow only same-origin task-result HTTP(S) URLs or same-origin share ``blob:`` URLs."""
    text = str(raw_url or "").strip()
    origin = format_origin(*allowed_origin_key)
    if not text:
        return {"allow": False, "kind": "", "reason": "empty_url", "message": f"Blocked download outside {origin}."}
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError:
        return {"allow": False, "kind": "", "reason": "invalid_url", "message": f"Blocked malformed download address outside {origin}."}
    scheme = (parsed.scheme or "").lower()
    if scheme == "file":
        return {"allow": False, "kind": "", "reason": "blocked_file_url", "message": "Local file URLs are blocked in remote server views."}
    if scheme == "blob":
        if parse_blob_origin_key(text) == allowed_origin_key:
            return {"allow": True, "kind": "share_blob", "reason": "same_origin_blob", "message": ""}
        return {"allow": False, "kind": "", "reason": "foreign_blob", "message": f"Blocked download outside {origin}."}
    if scheme not in ("http", "https"):
        return {"allow": False, "kind": "", "reason": "blocked_scheme", "message": f"Blocked unsupported download scheme in {origin} view."}
    if parsed.username is not None or parsed.password is not None:
        return {"allow": False, "kind": "", "reason": "embedded_credentials", "message": "Blocked download address with embedded credentials."}
    if parse_origin_key(text) != allowed_origin_key:
        return {"allow": False, "kind": "", "reason": "foreign_origin", "message": f"Blocked download outside {origin}."}
    if not is_task_result_path(parsed.path):
        return {"allow": False, "kind": "", "reason": "unsupported_download_path", "message": "Only task result files or Share saves can be downloaded here."}
    return {"allow": True, "kind": "task_result", "reason": "same_origin_task_result", "message": ""}


def is_attachment_disposition(headers: Any) -> bool:
    """True iff HTTP headers declare ``Content-Disposition: attachment``."""
    value: Any = None
    if isinstance(headers, str):
        value = headers
    elif headers is not None and hasattr(headers, "items"):
        try:
            value = next((v for k, v in headers.items() if str(k or "").strip().lower() == "content-disposition"), None)
        except Exception:
            value = None
    elif headers is not None and hasattr(headers, "allKeys"):
        try:
            value = next((headers[k] for k in headers.allKeys() if str(k or "").strip().lower() == "content-disposition"), None)
        except Exception:
            value = None
    return value is not None and str(value).split(";", 1)[0].strip().lower() == "attachment"


def sanitize_download_filename(raw_name: Any, fallback: str = "download") -> str:
    """Sanitize a suggested filename before seeding ``NSSavePanel``."""
    safe_fallback = fallback or "download"
    text = _UNSAFE_NAME_CHARS_RE.sub("", str(raw_name or ""))
    parts = [p for p in text.replace("\\", "/").split("/") if p]
    candidate = _WHITESPACE_RE.sub(" ", (parts[-1] if parts else "").replace(":", "_")).strip().lstrip(".").strip()
    if not candidate or candidate in (".", ".."):
        return safe_fallback
    if len(candidate) > _MAX_FILENAME_LENGTH:
        dot = candidate.rfind(".")
        suffix = candidate[dot:] if 0 < dot < len(candidate) - 1 else ""
        if suffix and len(suffix) <= _MAX_PRESERVED_SUFFIX:
            stem = candidate[: _MAX_FILENAME_LENGTH - len(suffix)].rstrip(" .")
            return f"{stem or safe_fallback}{suffix}"
        return candidate[:_MAX_FILENAME_LENGTH].rstrip(" .") or safe_fallback
    return candidate


def parse_security_origin_key(sec_origin: Any) -> Optional[tuple[str, str, int]]:
    """Extract canonical ``(scheme, host, port)`` from a ``WKSecurityOrigin``."""
    if sec_origin is None:
        return None
    try:
        proto = str(sec_origin.protocol() or "").strip().lower()
        host = str(sec_origin.host() or "").strip().lower()
        port_raw = int(sec_origin.port()) if hasattr(sec_origin, "port") else 0
    except Exception:
        return None
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if proto not in ("http", "https") or not host:
        return None
    port = port_raw if port_raw > 0 else (443 if proto == "https" else 80)
    return (proto, host, port) if 1 <= port <= 65535 else None


def _has_objc_method(obj: Any, py_name: str, sel_name: str) -> bool:
    if obj is None:
        return False
    if hasattr(obj, "respondsToSelector_"):
        try:
            if not bool(obj.respondsToSelector_(sel_name)):
                return False
        except Exception:
            return False
    return callable(getattr(obj, py_name, None))


def _url_string(url_obj: Any) -> str:
    try:
        return str(url_obj.absoluteString() or "") if url_obj is not None else ""
    except Exception:
        return ""


def _response_status_code(response: Any) -> Optional[int]:
    if response is None or not hasattr(response, "statusCode"):
        return None
    try:
        return int(response.statusCode())
    except Exception:
        return None


def _verify_frame_matches(frame: Any, *, expected_webview: Any, allowed_origin_key: tuple[str, str, int], require_present: bool) -> dict[str, Any]:
    origin = format_origin(*allowed_origin_key)
    if frame is None:
        if require_present:
            return {"ok": False, "reason": "missing_originating_frame", "message": "Blocked download without a verified source frame."}
        return {"ok": True, "reason": "ok", "message": ""}
    if not _has_objc_method(frame, "isMainFrame", "isMainFrame") or not bool(frame.isMainFrame()):
        return {"ok": False, "reason": "subframe_download_blocked", "message": f"Blocked download from embedded frame in {origin}."}
    if _has_objc_method(frame, "webView", "webView"):
        frame_wv = frame.webView()
        if frame_wv is not None and expected_webview is not None and frame_wv is not expected_webview:
            return {"ok": False, "reason": "webview_mismatch", "message": "Blocked download from an unexpected view."}
    checked = False
    if _has_objc_method(frame, "securityOrigin", "securityOrigin"):
        sec_origin = frame.securityOrigin()
        if sec_origin is not None:
            checked = True
            if parse_security_origin_key(sec_origin) != allowed_origin_key:
                return {"ok": False, "reason": "originating_frame_origin_mismatch", "message": f"Blocked download from unexpected source outside {origin}."}
    if _has_objc_method(frame, "request", "request"):
        req = frame.request()
        req_url = _url_string(req.URL() if req is not None and hasattr(req, "URL") else None)
        if req_url:
            checked = True
            if parse_origin_key(req_url) != allowed_origin_key:
                return {"ok": False, "reason": "originating_frame_origin_mismatch", "message": f"Blocked download from unexpected source outside {origin}."}
    if require_present and not checked:
        return {"ok": False, "reason": "originating_frame_origin_unverifiable", "message": f"Blocked download with unverified source origin in {origin}."}
    return {"ok": True, "reason": "ok", "message": ""}


def verify_native_download_evidence(download: Any, *, expected_webview: Any, allowed_origin_key: tuple[str, str, int]) -> dict[str, Any]:
    """Fail-closed check of macOS 15.2+ ``WKDownload`` user-initiation and frame evidence."""
    if download is None:
        return {"ok": False, "reason": "missing_download", "message": "Download could not be verified."}
    if _has_objc_method(download, "webView", "webView"):
        dl_wv = download.webView()
        if dl_wv is not None and expected_webview is not None and dl_wv is not expected_webview:
            return {"ok": False, "reason": "webview_mismatch", "message": "Blocked download from an unexpected view."}
    if not _has_objc_method(download, "isUserInitiated", "isUserInitiated"):
        return {"ok": False, "reason": "user_initiation_unverifiable", "message": "Saving files requires macOS 15.2+ user-gesture verification."}
    if not bool(download.isUserInitiated()):
        return {"ok": False, "reason": "not_user_initiated", "message": "Blocked download that was not started by a direct user action."}
    if not _has_objc_method(download, "originatingFrame", "originatingFrame"):
        return {"ok": False, "reason": "originating_frame_unverifiable", "message": "Saving files requires macOS 15.2+ source-frame verification."}
    return _verify_frame_matches(download.originatingFrame(), expected_webview=expected_webview, allowed_origin_key=allowed_origin_key, require_present=True)


def decide_download_action_policy(
    allowed_origin_key: tuple[str, str, int],
    target_url: Any,
    *,
    should_perform_download: bool,
    is_main_frame: bool = True,
    source_frame_ok: bool = True,
    source_frame_reason: str = "",
    source_frame_message: str = "",
    is_active: bool = True,
    busy: bool = False,
    native_download_supported: bool = True,
) -> dict[str, Any]:
    """Gate transitioning an explicit ``WKNavigationAction`` to ``WKDownload`` for verification."""
    if not should_perform_download:
        return {"handled": False, "policy": None, "kind": "", "reason": "not_download", "message": ""}
    origin = format_origin(*allowed_origin_key)
    if not is_active:
        return {"handled": True, "policy": WK_NAV_ACTION_CANCEL, "kind": "", "reason": "inactive_view", "message": ""}
    if not is_main_frame:
        return {"handled": True, "policy": WK_NAV_ACTION_CANCEL, "kind": "", "reason": "subframe_download_blocked", "message": f"Blocked download from embedded frame in {origin}."}
    if not source_frame_ok:
        return {"handled": True, "policy": WK_NAV_ACTION_CANCEL, "kind": "", "reason": source_frame_reason or "subframe_download_blocked", "message": source_frame_message or f"Blocked download from embedded frame in {origin}."}
    if not native_download_supported:
        return {"handled": True, "policy": WK_NAV_ACTION_CANCEL, "kind": "", "reason": "download_unsupported", "message": "Saving files requires macOS 15.2 or later."}
    classified = classify_download_url(allowed_origin_key, target_url)
    if not classified["allow"]:
        return {"handled": True, "policy": WK_NAV_ACTION_CANCEL, "kind": "", "reason": classified["reason"], "message": classified["message"]}
    if busy:
        return {"handled": True, "policy": WK_NAV_ACTION_CANCEL, "kind": classified["kind"], "reason": "download_busy", "message": "Finish or cancel the current download first."}
    return {"handled": True, "policy": WK_NAV_ACTION_DOWNLOAD, "kind": classified["kind"], "reason": classified["reason"], "message": ""}


def decide_download_response_policy(
    allowed_origin_key: tuple[str, str, int],
    response_url: Any,
    status_code: int,
    *,
    is_main_frame: bool = True,
    can_show_mime: bool = True,
    headers: Any = None,
    is_active: bool = True,
    busy: bool = False,
    native_download_supported: bool = True,
) -> dict[str, Any]:
    """Gate transitioning an attachment/non-renderable response to ``WKDownload`` for verification."""
    if bool(can_show_mime) and not is_attachment_disposition(headers):
        return {"policy": WK_NAV_RESPONSE_ALLOW, "reason": "renderable", "message": ""}
    if not is_main_frame:
        return {"policy": WK_NAV_RESPONSE_CANCEL, "reason": "subframe_download_blocked", "message": ""}
    if not is_active:
        return {"policy": WK_NAV_RESPONSE_CANCEL, "reason": "inactive_view", "message": ""}
    classified = classify_download_url(allowed_origin_key, response_url)
    if not classified["allow"] or classified["kind"] != "task_result":
        return {"policy": WK_NAV_RESPONSE_CANCEL, "reason": classified["reason"], "message": classified["message"]}
    code = int(status_code)
    if not (200 <= code < 300):
        return {"policy": WK_NAV_RESPONSE_CANCEL, "reason": "http_error", "message": f"Download failed (HTTP {code})."}
    if not native_download_supported:
        return {"policy": WK_NAV_RESPONSE_CANCEL, "reason": "download_unsupported", "message": "Saving files requires macOS 15.2 or later."}
    if busy:
        return {"policy": WK_NAV_RESPONSE_CANCEL, "reason": "download_busy", "message": "Finish or cancel the current download first."}
    return {"policy": WK_NAV_RESPONSE_DOWNLOAD, "reason": "response_download", "message": ""}


def decide_download_redirect_policy(allowed_origin_key: tuple[str, str, int], target_url: Any, *, redirect_count: int = 0) -> dict[str, Any]:
    """Allow only same-origin task-result HTTP(S) redirects within ``MAX_DOWNLOAD_REDIRECTS``."""
    origin = format_origin(*allowed_origin_key)
    if int(redirect_count) >= MAX_DOWNLOAD_REDIRECTS:
        return {"policy": WK_DOWNLOAD_REDIRECT_CANCEL, "reason": "too_many_redirects", "message": "Blocked download with too many redirects."}
    classified = classify_download_url(allowed_origin_key, target_url)
    if classified["allow"] and classified["kind"] == "task_result":
        return {"policy": WK_DOWNLOAD_REDIRECT_ALLOW, "reason": "same_origin_redirect", "message": ""}
    return {"policy": WK_DOWNLOAD_REDIRECT_CANCEL, "reason": "cross_origin_redirect", "message": f"Blocked download redirect outside {origin}."}


def decide_download_destination_response(
    allowed_origin_key: tuple[str, str, int],
    *,
    original_url: Any,
    response_url: Any,
    status_code: Optional[int] = None,
    is_active: bool = True,
) -> dict[str, Any]:
    """Final response check right before offering the modeless Save chooser."""
    origin = format_origin(*allowed_origin_key)
    if not is_active:
        return {"allow": False, "kind": "", "reason": "inactive_view", "message": ""}
    orig_text, resp_text = str(original_url or "").strip(), str(response_url or "").strip()
    if not orig_text and not resp_text:
        return {"allow": False, "kind": "", "reason": "empty_url", "message": f"Blocked download outside {origin}."}
    orig_check = classify_download_url(allowed_origin_key, orig_text) if orig_text else None
    if orig_check is not None and not orig_check["allow"]:
        return {"allow": False, "kind": "", "reason": orig_check["reason"], "message": orig_check["message"]}
    resp_check = classify_download_url(allowed_origin_key, resp_text) if resp_text else None
    if resp_check is not None and not resp_check["allow"]:
        return {"allow": False, "kind": "", "reason": resp_check["reason"], "message": resp_check["message"]}
    if orig_check is not None and resp_check is not None and orig_check["kind"] != resp_check["kind"]:
        return {"allow": False, "kind": "", "reason": "scheme_mismatch", "message": f"Blocked unexpected download response from {origin}."}
    kind = (resp_check or orig_check)["kind"]  # type: ignore[index]
    if kind == "task_result":
        if resp_check is None:
            return {"allow": False, "kind": "", "reason": "missing_response_url", "message": f"Blocked download outside {origin}."}
        if status_code is None:
            return {"allow": False, "kind": "task_result", "reason": "http_error", "message": "No successful HTTP file response was confirmed."}
        if not (200 <= int(status_code) < 300):
            return {"allow": False, "kind": "task_result", "reason": "http_error", "message": f"Download failed (HTTP {int(status_code)})."}
    return {"allow": True, "kind": kind, "reason": "ok", "message": ""}


def validate_download_destination_path(raw_path: Any) -> dict[str, Any]:
    """Read-only destination check: never unlinks/replaces existing files, folders, or links."""
    text = str(raw_path or "")  # panel.URL().path() is a literal filesystem name
    if not text:
        return {"ok": False, "path": "", "reason": "empty_path", "error": "No save destination was selected."}
    target = pathlib.Path(text)
    if os.path.lexists(target):
        return {"ok": False, "path": "", "reason": "already_exists", "error": "Choose a new filename."}
    return {"ok": True, "path": str(target), "reason": "ok", "error": ""}


def _wrap_wk_completion(handler: Any, arg_types: tuple[bytes, ...], *, binder: Optional[Callable[[Any, tuple[bytes, ...]], Any]] = None) -> Callable[..., Any]:
    """Reuse ``launcher_remote_view._wk_completion`` for unsigned WebKit ObjC blocks."""
    sig = getattr(handler, "__block_signature__", _UNSET)
    if sig is _UNSET or sig is not None:
        return handler
    if binder is not None:
        return binder(handler, arg_types)
    from ouroboros.launcher_remote_view import _wk_completion

    return _wk_completion(handler, arg_types)


def supports_verified_wk_download(webkit_module: Any = None) -> bool:
    """True when WebKit exposes ``WKDownload`` with macOS 15.2+ gesture/frame verification."""
    mod = webkit_module
    if mod is None:
        try:
            import WebKit as mod  # type: ignore[no-redef]
        except Exception:
            return False
    dl_cls = getattr(mod, "WKDownload", None)
    if dl_cls is None:
        return False
    if hasattr(dl_cls, "instancesRespondToSelector_"):
        try:
            return bool(dl_cls.instancesRespondToSelector_("isUserInitiated") and dl_cls.instancesRespondToSelector_("originatingFrame"))
        except Exception:
            return False
    return True


def _ensure_download_delegate_class() -> Any:
    if (cached := _download_classes.get("download_delegate")) is not None:
        return cached
    import Foundation
    import objc
    import WebKit  # noqa: F401 - loads WebKit protocol metadata

    protocols = []
    try:
        protocols.append(objc.protocolNamed("WKDownloadDelegate"))
    except objc.error:
        log.debug("Protocol WKDownloadDelegate unavailable in PyObjC metadata.")

    class OuroborosRemoteDownloadDelegate(Foundation.NSObject, protocols=protocols):
        @objc.python_method
        def _bind(self, handler, arg_types: tuple[bytes, ...]):
            owner = getattr(self, "owner", None)
            return _wrap_wk_completion(handler, arg_types, binder=getattr(owner, "_wrap_completion", None) if owner is not None else None)

        def download_decideDestinationUsingResponse_suggestedFilename_completionHandler_(self, download, response, suggested_filename, handler):
            wrapped = self._bind(handler, (b"@",))
            if (owner := getattr(self, "owner", None)) is None:
                wrapped(None)
                return
            try:
                owner._on_decide_destination(download, response, suggested_filename, wrapped)
            except Exception:
                log.warning("Remote download destination handler failed.", exc_info=True)
                try:
                    wrapped(None)
                except Exception:
                    log.debug("Fallback destination cancellation failed.", exc_info=True)

        def download_willPerformHTTPRedirection_newRequest_decisionHandler_(self, download, response, request, handler):
            wrapped = self._bind(handler, (b"q",))
            policy = WK_DOWNLOAD_REDIRECT_CANCEL
            if (owner := getattr(self, "owner", None)) is not None:
                try:
                    policy = int(owner._on_redirect(download, response, request))
                except Exception:
                    log.warning("Remote download redirect check failed; cancelling.", exc_info=True)
            wrapped(policy)

        def download_didReceiveAuthenticationChallenge_completionHandler_(self, download, challenge, handler):
            wrapped = self._bind(handler, (b"q", b"@"))
            disposition = 3  # NSURLSessionAuthChallengeRejectProtectionSpace
            if (owner := getattr(self, "owner", None)) is not None:
                try:
                    disposition = int(owner._on_auth_challenge(download, challenge))
                except Exception:
                    log.warning("Remote download auth check failed; rejecting.", exc_info=True)
            wrapped(disposition, None)

        def downloadDidFinish_(self, download):
            if (owner := getattr(self, "owner", None)) is not None:
                try:
                    owner._on_finish(download)
                except Exception:
                    log.debug("Remote download finish callback failed.", exc_info=True)

        def download_didFailWithError_resumeData_(self, download, error, resume_data):
            if (owner := getattr(self, "owner", None)) is not None:
                try:
                    owner._on_fail(download, error, resume_data)
                except Exception:
                    log.debug("Remote download failure callback failed.", exc_info=True)

    _download_classes["download_delegate"] = OuroborosRemoteDownloadDelegate
    return OuroborosRemoteDownloadDelegate


@dataclass
class _ActiveDownload:
    session_token: int
    origin: str
    origin_key: tuple[str, str, int]
    webview: Any
    download: Any
    delegate: Any
    suggested_name: str = "download"
    saved_name: str = ""
    panel: Any = None
    finish_destination: Optional[Callable[[Any], None]] = None
    destination_decided: bool = False
    redirect_count: int = 0
    cancelled: bool = False
    cancel_message: str = ""
    cancel_tone: str = "meta"


class RemoteDownloadManager:
    """Manages one natively verified ``WKDownload`` and modeless ``NSSavePanel`` at a time."""

    def __init__(
        self,
        *,
        get_session: Callable[[], Any],
        on_status: Optional[Callable[[Any, str, str], None]] = None,
        is_closed: Optional[Callable[[], bool]] = None,
        wrap_completion: Optional[Callable[[Any, tuple[bytes, ...]], Any]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._get_session = get_session
        self._on_status = on_status
        self._is_closed = is_closed or (lambda: False)
        self._wrap_completion = wrap_completion
        self._clock = clock
        self._active: Optional[_ActiveDownload] = None
        self._handoff_pending: Optional[tuple[int, float]] = None

    @property
    def is_busy(self) -> bool:
        if self._active is not None:
            return True
        if self._handoff_pending is None:
            return False
        token, started = self._handoff_pending
        session = self._get_session()
        if session is None or session.token != token or (self._clock() - started) > _HANDOFF_GRACE_SEC:
            self._handoff_pending = None
            return False
        return True

    @property
    def has_open_chooser(self) -> bool:
        rec = self._active
        return bool(rec is not None and rec.panel is not None and not rec.destination_decided)

    def _emit_status(self, session: Any, message: str, tone: str = "meta") -> None:
        if not message or self._on_status is None:
            return
        current = self._get_session()
        if current is not None and session is not None and current.token == session.token:
            self._on_status(current, message, tone)

    def _session_ready(self, session: Any, webview: Any) -> bool:
        return bool(not self._is_closed() and session is not None and session.webview is webview and session.filter_installed)

    def decide_navigation_action(self, session: Any, webview: Any, action: Any) -> Optional[int]:
        """Return ``None`` (normal nav), ``2`` (transition to ``WKDownload``), or ``0`` (cancel)."""
        if not self._session_ready(session, webview) or action is None:
            return None
        if not (bool(action.shouldPerformDownload()) if hasattr(action, "shouldPerformDownload") else False):
            return None
        target_frame = action.targetFrame() if hasattr(action, "targetFrame") else None
        is_main = bool(target_frame is None or target_frame.isMainFrame())
        source_check = _verify_frame_matches(
            action.sourceFrame() if hasattr(action, "sourceFrame") else None,
            expected_webview=session.webview,
            allowed_origin_key=session.origin_key,
            require_present=False,
        )
        req = action.request() if hasattr(action, "request") else None
        url = _url_string(req.URL() if req is not None else None)
        decision = decide_download_action_policy(
            session.origin_key, url, should_perform_download=True, is_main_frame=is_main,
            source_frame_ok=source_check["ok"], source_frame_reason=source_check["reason"],
            source_frame_message=source_check["message"], is_active=bool(session.active),
            busy=self.is_busy, native_download_supported=supports_verified_wk_download(),
        )
        if int(decision["policy"]) == WK_NAV_ACTION_DOWNLOAD:
            self._handoff_pending = (session.token, self._clock())
            return WK_NAV_ACTION_DOWNLOAD
        log.info("Remote view blocked download action (%s): %s", decision["reason"], sanitize_url_for_log(url))
        if decision["message"]:
            self._emit_status(session, decision["message"], "warn")
        return WK_NAV_ACTION_CANCEL

    def decide_navigation_response(self, session: Any, webview: Any, response: Any) -> int:
        """Gate an already-allowed same-origin ``WKNavigationResponse`` (returns 0, 1, or 2)."""
        if not self._session_ready(session, webview) or response is None:
            return WK_NAV_RESPONSE_CANCEL
        resp = response.response() if hasattr(response, "response") else None
        url = _url_string(resp.URL() if resp is not None else None)
        status_code = _response_status_code(resp)
        decision = decide_download_response_policy(
            session.origin_key, url, 0 if status_code is None else status_code,
            is_main_frame=bool(response.isForMainFrame()) if hasattr(response, "isForMainFrame") else True,
            can_show_mime=bool(response.canShowMIMEType()) if hasattr(response, "canShowMIMEType") else True,
            headers=resp.allHeaderFields() if resp is not None and hasattr(resp, "allHeaderFields") else None,
            is_active=bool(session.active), busy=self.is_busy, native_download_supported=supports_verified_wk_download(),
        )
        policy = int(decision["policy"])
        if policy == WK_NAV_RESPONSE_DOWNLOAD:
            self._handoff_pending = (session.token, self._clock())
            return WK_NAV_RESPONSE_DOWNLOAD
        if policy == WK_NAV_RESPONSE_CANCEL:
            log.info("Remote view blocked download response (%s): %s", decision["reason"], sanitize_url_for_log(url))
            if decision["message"]:
                self._emit_status(session, decision["message"], "warn")
        return policy

    def attach_download(self, session: Any, webview: Any, download: Any) -> bool:
        """Verify native ``WKDownload`` evidence and attach our delegate, or cancel immediately."""
        if download is None:
            return False
        self._handoff_pending = None
        if not self._session_ready(session, webview) or not session.active:
            self._cancel_raw_download(download)
            return False
        if self._active is not None:
            self._emit_status(session, "Finish or cancel the current download first.", "warn")
            self._cancel_raw_download(download)
            return False
        evidence = verify_native_download_evidence(download, expected_webview=session.webview, allowed_origin_key=session.origin_key)
        if not evidence["ok"]:
            log.info("Remote download refused (%s).", evidence["reason"])
            self._emit_status(session, evidence["message"], "warn")
            self._cancel_raw_download(download)
            return False
        delegate = _ensure_download_delegate_class().alloc().init()
        delegate.owner = self
        record = _ActiveDownload(
            session_token=session.token, origin=session.origin, origin_key=session.origin_key,
            webview=session.webview, download=download, delegate=delegate,
        )
        self._active = record
        try:
            download.setDelegate_(delegate)
        except Exception:
            log.warning("Could not attach WKDownloadDelegate; cancelling download.", exc_info=True)
            self._release_record(record, cancel_download=True)
            return False
        self._emit_status(session, "Preparing download…", "meta")
        return True

    def dismiss_pending_chooser(self) -> None:
        """Dismiss an unconfirmed Save chooser immediately (e.g. on ``← This Mac``)."""
        self._handoff_pending = None
        if self._active is not None and not self._active.destination_decided:
            self._cancel_record(self._active, message="", tone="meta", cancel_download=True)

    def teardown(self) -> None:
        """Immediately cancel any open Save chooser and in-flight ``WKDownload`` without blocking."""
        self._handoff_pending = None
        if self._active is not None:
            self._cancel_record(self._active, message="", tone="meta", cancel_download=True)

    def _on_redirect(self, download: Any, _response: Any, request: Any) -> int:
        rec, session = self._active, self._get_session()
        if rec is None or rec.download is not download or rec.cancelled or self._is_closed() or session is None or session.token != rec.session_token:
            return WK_DOWNLOAD_REDIRECT_CANCEL
        new_url = _url_string(request.URL() if request is not None else None)
        decision = decide_download_redirect_policy(rec.origin_key, new_url, redirect_count=rec.redirect_count)
        if decision["policy"] == WK_DOWNLOAD_REDIRECT_ALLOW:
            rec.redirect_count += 1
            return WK_DOWNLOAD_REDIRECT_ALLOW
        log.info("Remote download blocked redirect (%s): %s", decision["reason"], sanitize_url_for_log(new_url))
        rec.cancelled, rec.cancel_message, rec.cancel_tone = True, decision["message"], "warn"
        self._emit_status(session, decision["message"], "warn")
        self._release_record(rec, cancel_download=False)
        return WK_DOWNLOAD_REDIRECT_CANCEL

    def _on_auth_challenge(self, download: Any, challenge: Any) -> int:
        rec = self._active
        if rec is None or rec.download is not download or rec.cancelled or self._is_closed():
            return 3
        space = challenge.protectionSpace() if challenge is not None else None
        disposition = decide_auth_challenge(str(space.authenticationMethod()) if space is not None else "")
        try:
            import Foundation

            return int(getattr(Foundation, "NSURLSessionAuthChallengePerformDefaultHandling", 1)) if disposition == "perform_default" else int(getattr(Foundation, "NSURLSessionAuthChallengeRejectProtectionSpace", 3))
        except Exception:
            return 1 if disposition == "perform_default" else 3

    def _abort_destination(self, rec: _ActiveDownload, session: Any, finish_once: Callable[[Any], None], message: str = "", tone: str = "warn") -> None:
        rec.cancelled = True
        if message:
            self._emit_status(session, message, tone)
        finish_once(None)
        self._release_record(rec, cancel_download=False)

    def _on_decide_destination(self, download: Any, response: Any, suggested_filename: Any, completion_handler: Callable[[Any], None]) -> None:
        called = False

        def finish_once(dest_url: Any) -> None:
            nonlocal called
            if not called:
                called = True
                completion_handler(dest_url)

        rec, session = self._active, self._get_session()
        if (
            rec is None or rec.download is not download or rec.cancelled or self._is_closed()
            or session is None or session.token != rec.session_token or session.webview is not rec.webview
        ):
            finish_once(None)
            if rec is not None and rec.download is download:
                self._release_record(rec, cancel_download=False)
            return

        evidence = verify_native_download_evidence(download, expected_webview=rec.webview, allowed_origin_key=rec.origin_key)
        if not evidence["ok"]:
            log.info("Remote download refused before chooser (%s).", evidence["reason"])
            self._abort_destination(rec, session, finish_once, evidence["message"], "warn")
            return

        orig_req = download.originalRequest() if hasattr(download, "originalRequest") else None
        orig_url = _url_string(orig_req.URL() if orig_req is not None else None)
        resp_url = _url_string(response.URL() if response is not None and hasattr(response, "URL") else None)
        verdict = decide_download_destination_response(
            rec.origin_key, original_url=orig_url, response_url=resp_url,
            status_code=_response_status_code(response), is_active=bool(session.active),
        )
        if not verdict["allow"]:
            log.info("Remote download refused destination (%s): %s", verdict["reason"], sanitize_url_for_log(resp_url or orig_url))
            self._abort_destination(rec, session, finish_once, verdict["message"], "error" if verdict["reason"] == "http_error" else "warn")
            return

        raw_name = suggested_filename or (response.suggestedFilename() if response is not None and hasattr(response, "suggestedFilename") else "")
        rec.suggested_name = sanitize_download_filename(raw_name)
        rec.finish_destination = finish_once

        import AppKit

        panel = AppKit.NSSavePanel.savePanel()
        panel.setNameFieldStringValue_(rec.suggested_name)
        if hasattr(panel, "setCanCreateDirectories_"):
            panel.setCanCreateDirectories_(True)
        if hasattr(panel, "setAllowsOtherFileTypes_"):
            panel.setAllowsOtherFileTypes_(True)
        if hasattr(panel, "setMessage_"):
            panel.setMessage_(f"Save file from {rec.origin}")
        rec.panel = panel
        ok_code = int(getattr(AppKit, "NSModalResponseOK", NS_MODAL_RESPONSE_OK))

        def on_panel_done(result: int) -> None:
            rec.panel = None
            if rec.cancelled or rec.destination_decided or self._is_closed():
                finish_once(None)
                return
            current = self._get_session()
            if current is None or current.token != rec.session_token or not current.active or current.webview is not rec.webview or self._active is not rec:
                self._abort_destination(rec, current, finish_once)
                return
            rec.destination_decided = True
            if int(result) != ok_code:
                rec.cancel_message, rec.cancel_tone = "Save cancelled.", "meta"
                self._abort_destination(rec, current, finish_once, "Save cancelled.", "meta")
                return
            dest_url = panel.URL() if hasattr(panel, "URL") else None
            if dest_url is None or (hasattr(dest_url, "isFileURL") and not bool(dest_url.isFileURL())):
                self._abort_destination(rec, current, finish_once, "Could not resolve save destination.", "error")
                return
            checked = validate_download_destination_path(dest_url.path() if hasattr(dest_url, "path") else "")
            if not checked["ok"]:
                self._abort_destination(rec, current, finish_once, checked["error"], "warn" if checked["reason"] == "already_exists" else "error")
                return
            rec.saved_name = sanitize_download_filename(pathlib.Path(checked["path"]).name, fallback=rec.suggested_name)
            self._emit_status(current, f"Saving {rec.saved_name}…", "meta")
            finish_once(dest_url)

        try:
            # Modeless chooser keeps the main window's Local Panic immediately clickable.
            panel.beginWithCompletionHandler_(on_panel_done)
        except Exception:
            log.warning("Could not open macOS Save chooser for remote download.", exc_info=True)
            rec.panel = None
            self._abort_destination(rec, session, finish_once, "Could not open the save dialog.", "error")

    def _on_finish(self, download: Any) -> None:
        rec = self._active
        if rec is None or rec.download is not download:
            return
        session = self._get_session()
        if not rec.cancelled and session is not None and session.token == rec.session_token:
            self._emit_status(session, f"Saved {rec.saved_name or rec.suggested_name or 'file'}.", "meta")
        self._release_record(rec, cancel_download=False)

    def _on_fail(self, download: Any, error: Any, _resume_data: Any) -> None:
        rec = self._active
        if rec is None or rec.download is not download:
            return
        session = self._get_session()
        if session is not None and session.token == rec.session_token:
            if rec.cancelled:
                if rec.cancel_message:
                    self._emit_status(session, rec.cancel_message, rec.cancel_tone)
            else:
                code = int(error.code()) if error is not None and hasattr(error, "code") else 0
                if code == _NS_URL_ERROR_CANCELLED:
                    self._emit_status(session, "Save cancelled.", "meta")
                else:
                    desc = str(error.localizedDescription()) if error is not None and hasattr(error, "localizedDescription") else "Download failed."
                    self._emit_status(session, f"Download failed: {desc}", "error")
        self._release_record(rec, cancel_download=False)

    def _cancel_record(self, rec: _ActiveDownload, *, message: str, tone: str, cancel_download: bool) -> None:
        rec.cancelled, rec.destination_decided, rec.cancel_message, rec.cancel_tone = True, True, message, tone
        panel, rec.panel = rec.panel, None
        finish, rec.finish_destination = rec.finish_destination, None
        if panel is not None:
            self._dismiss_panel(panel)
        if finish is not None:
            try:
                finish(None)
            except Exception:
                log.debug("Pending download destination cancellation raised.", exc_info=True)
        self._release_record(rec, cancel_download=cancel_download)

    def _release_record(self, rec: _ActiveDownload, *, cancel_download: bool) -> None:
        if self._active is rec:
            self._active = None
        if cancel_download and rec.download is not None:
            self._cancel_raw_download(rec.download)
        if rec.download is not None:
            try:
                rec.download.setDelegate_(None)
            except Exception:
                log.debug("WKDownload setDelegate_(None) skipped.", exc_info=True)
        if rec.delegate is not None:
            rec.delegate.owner = None
        rec.download = rec.delegate = rec.panel = rec.finish_destination = None

    @staticmethod
    def _cancel_raw_download(download: Any) -> None:
        try:
            if hasattr(download, "setDelegate_"):
                download.setDelegate_(None)
            if hasattr(download, "cancel_"):
                download.cancel_(None)
        except Exception:
            log.debug("WKDownload cancel_(None) skipped.", exc_info=True)

    @staticmethod
    def _dismiss_panel(panel: Any) -> None:
        try:
            if hasattr(panel, "cancel_"):
                panel.cancel_(None)
            elif hasattr(panel, "orderOut_"):
                panel.orderOut_(None)
        except Exception:
            try:
                if hasattr(panel, "orderOut_"):
                    panel.orderOut_(None)
            except Exception:
                log.debug("NSSavePanel dismissal skipped.", exc_info=True)
