"""The owner's extra certificate bundle for the Claudexor engine Ouroboros starts itself, and for the app's own downloads.

``OUROBOROS_EXTRA_CA_BUNDLE`` serves Ouroboros's own clients through ``net_transport``. The engine is Node, and so is every
Node program it runs, installers included: Node reads ``NODE_EXTRA_CA_CERTS`` once, as it starts. Codex reads
``CODEX_CA_CERTIFICATE``, ahead of ``SSL_CERT_FILE``, each time it builds an HTTP client. ``engine_trust`` gives a new
engine's environment the owner's own file as the setting reads at that start (never a running task's older copy), in both
variables and only at our own start: never at an attach, a stop or for another process, and never as ``SSL_CERT_FILE``,
which would replace every other trust store instead of adding to it. An existing Node or Codex variable wins even if empty;
a nonempty ``SSL_CERT_FILE`` also decides Codex's trust. The file is not read when both readers are already decided.

The file passes only as Node and Codex read it: a full path to a regular file with comments and ordinary
``CERTIFICATE`` blocks, each marker on its own line, each block exactly one DER certificate,
and no byte-order mark anywhere (Node and Codex skip a certificate behind one). Another kind of block does not pass, a
``TRUSTED CERTIFICATE`` included, since its trust limits would be lost. A file that does not pass is not given: the engine
still starts and its Accounts row names the fixed reason, never the path, the file's bytes or a library's text.
"""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from ouroboros.net_transport import ExtraCaBundleError, ExtraCaBundleUnreadable, extra_ca_context, load_extra_ca_file

log = logging.getLogger(__name__)
KEY = "OUROBOROS_EXTRA_CA_BUNDLE"
NODE, CODEX, SSL_FILE = "NODE_EXTRA_CA_CERTS", "CODEX_CA_CERTIFICATE", "SSL_CERT_FILE"
# The fixed reasons a refused file has (the Accounts row shows one).
NOT_A_FULL_PATH, FILE_UNREADABLE, NOT_A_CERTIFICATE_FILE = "not_a_full_path", "file_unreadable", "not_a_certificate_file"
UNSUPPORTED_BLOCK, BYTE_ORDER_MARK, NOT_PLAIN_CERTIFICATE, CHECK_UNAVAILABLE = (
    "unsupported_block", "byte_order_mark", "not_plain_certificate", "check_unavailable")
_BEGIN_CERT, _END_CERT = b"-----BEGIN CERTIFICATE-----", b"-----END CERTIFICATE-----"


class EngineCaRefused(Exception):
    """The file cannot be given to a new engine; the exception carries only a fixed reason."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def current_setting() -> str:
    """The setting as Settings reads it now (document, environment, deployment policy): what a task started earlier keeps
    is not it. The engine start and the app's own downloads read this, so a save, a clear and an Undo reach them."""
    from ouroboros.settings_integrity import skill_settings

    return str(skill_settings(strict=True).get(KEY) or "").strip()


def downloads_trust() -> Optional[Any]:
    """The app's own download trust (``claudexor_runtime``): httpx's context with the owner's file, None without the setting."""
    value = current_setting()
    try:
        return extra_ca_context(value) if value else None
    except ExtraCaBundleError:
        raise ExtraCaBundleError("Cannot use the Extra certificate bundle for this download. Check the PEM file in Settings.") from None
    except (OSError, ValueError):  # httpx could not build its base SSL context (e.g. the operator's own CA file)
        raise ExtraCaBundleError("Cannot load the default HTTPS trust for this download. Check the SSL environment.") from None


def _plain_certificates(data: bytes) -> None:
    """Check each ordinary PEM block and reject ambiguous markers, even after a usable first certificate."""
    if b"\xef\xbb\xbf" in data:
        raise EngineCaRefused(BYTE_ORDER_MARK)
    from cryptography import x509
    from cryptography.hazmat.primitives.serialization import Encoding

    body = None
    seen = False
    for line in data.split(b"\n"):
        line = line.removesuffix(b"\r")
        if line == _BEGIN_CERT and body is None:
            body = []
        elif line == _END_CERT and body is not None:
            try:
                der = base64.b64decode(b"".join(body), validate=True)
                if x509.load_der_x509_certificate(der).public_bytes(Encoding.DER) != der:
                    raise ValueError("trailing or non-DER data")
            except ValueError:
                raise EngineCaRefused(NOT_PLAIN_CERTIFICATE) from None
            body, seen = None, True
        elif b"-----BEGIN " in line or b"-----END " in line:
            other_block = line.startswith(b"-----BEGIN ") and line.endswith(b"-----") and _BEGIN_CERT not in line
            raise EngineCaRefused(UNSUPPORTED_BLOCK if other_block else NOT_PLAIN_CERTIFICATE)
        elif body is not None:
            body.extend(line.split())
    if body is not None or not seen:
        raise EngineCaRefused(NOT_PLAIN_CERTIFICATE)


def engine_ca_file(value: str) -> str:
    """The full path of the owner's file as Node and Codex can read it; ``EngineCaRefused`` names which check failed."""
    try:
        extra = Path(value).expanduser()
    except RuntimeError:  # an unknown home
        raise EngineCaRefused(FILE_UNREADABLE) from None
    if not extra.is_absolute():  # a relative path can name a different file under the engine's working folder
        raise EngineCaRefused(NOT_A_FULL_PATH)
    try:
        data = load_extra_ca_file(extra)
    except ExtraCaBundleUnreadable:
        raise EngineCaRefused(FILE_UNREADABLE) from None
    except ExtraCaBundleError:
        raise EngineCaRefused(NOT_A_CERTIFICATE_FILE) from None
    try:
        _plain_certificates(data)
    except ImportError:
        raise EngineCaRefused(CHECK_UNAVAILABLE) from None
    return str(extra)


def _decided(env: Dict[str, str]) -> list:
    """The operator's variables that already decide Node's and Codex's trust, by name only."""
    kept = [name for name in (NODE, CODEX) if name in env]
    if CODEX not in env and env.get(SSL_FILE):
        kept.append(SSL_FILE)
    return kept


def engine_trust(env: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """Give a new engine's ``env`` the owner's file and say what this start did: ``{given, kept}`` by variable name,
    with ``refused`` (a fixed reason) when the file was not given, or None with nothing to tell. When the setting
    could not be read, ``kept`` still names the variables that were set."""
    try:
        value = current_setting()
    except Exception:  # the setting could not be read: nothing is claimed, and the start goes on
        log.warning("Claudexor starts without reading %s", KEY)
        return {"given": [], "kept": _decided(env), "refused": CHECK_UNAVAILABLE}
    if not value:
        return None
    given = [name for name in (NODE, CODEX) if name not in env]
    kept = _decided(env)
    if CODEX in given and env.get(SSL_FILE):
        given.remove(CODEX)
    if not given:
        return {"given": [], "kept": kept}  # both readers decided by the operator's environment: the file is not read
    try:
        path = engine_ca_file(value)
    except EngineCaRefused as exc:
        log.warning("Claudexor starts without the extra certificate bundle: %s", exc.reason)
        return {"given": [], "kept": kept, "refused": exc.reason}
    except Exception:  # no check of the file may stop the start
        log.warning("Claudexor starts without the extra certificate bundle: %s", CHECK_UNAVAILABLE)
        return {"given": [], "kept": kept, "refused": CHECK_UNAVAILABLE}
    env.update(dict.fromkeys(given, path))
    return {"given": given, "kept": kept}
