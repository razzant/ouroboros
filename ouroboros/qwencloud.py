"""QwenCloud's pay-as-you-go Chat endpoint, an explicit profile of a named OpenAI-compatible key (#5018, idea by its
author).

QwenCloud's own pages (docs.qwencloud.com, read 2026-12-08; docs only, no live probe): pay-as-you-go regions
answer at ``https://{region}.maas.qwencloudapi.com/compatible-mode/v1``, the bare host is Singapore
(developer-guides/getting-started/regions); a key works only in the region it was created in, another region
answering ``401 invalid_api_key``; ``GET /models`` is not served (401/404: developer-guides/clients-and-developer-tools/
deepseek-harness). Token Plan's own host is another product and no part of this profile.

A key is QwenCloud's only when its saved row says so: ``"profile": "qwencloud"`` on a named ``openai-compatible``
row, which Settings' Add key writes when QwenCloud is chosen. An address alone marks nothing: any other compatible
key, the built-in one and an older row already typed at such an address included, keeps the generic behaviour it
had. A profile row is saved at its canonical endpoint (``qwencloud_address``), always needs its key, sends only that
key and its own headers, has no model list to discover, and keeps its key only at that endpoint and profile
(``gateway/secret_rows.rehydrate_connections``). Recheck those pages, and the facts below with their dates, when a
QwenCloud answer names a code or field they do not, a region or model family is asked for that they do not list, or
the dates are a quarter old; the synthetic contract lives in ``tests/test_qwencloud_connection.py`` and
``web/tests/fixtures/qwencloud_urls.json``.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

PROFILE = "qwencloud"
KIND = "openai-compatible"
HOST = "maas.qwencloudapi.com"
PAYG_REGIONS = ("ap-southeast-1", "cn-beijing", "eu-central-1", "cn-hongkong", "ap-northeast-1", "us-east-1")
_PATHS = ("/compatible-mode/v1", "/compatible-mode/v1/")
_HOSTS = frozenset({HOST, *(f"{region}.{HOST}" for region in PAYG_REGIONS)})
_JS_TRIM = " \t\n\r\v\f"  # what JS ``trim`` removes in ASCII


def is_qwencloud_payg(base_url: Any) -> bool:
    """A listed pay-as-you-go region's Chat base URL, in one exact spelling set (the Settings page's ``isQwenCloudUrl``
    accepts the same): ``https`` and a listed host in any letter case, nothing else in the authority (no port, empty
    port, userinfo or trailing dot), the exact path with at most one final ``/``, no ``?`` or ``#``."""
    text = base_url.strip(_JS_TRIM) if isinstance(base_url, str) else ""
    if not text.isascii() or any(c <= " " or c in "?#\x7f" for c in text):  # urlsplit would drop tabs and newlines
        return False
    try:
        parts = urlsplit(text)
    except ValueError:  # a mistyped address (an unclosed ``[``) is simply not QwenCloud's
        return False
    return parts.scheme.lower() == "https" and parts.netloc.lower() in _HOSTS and parts.path in _PATHS


def qwencloud_address(base_url: Any) -> str:
    """Which pay-as-you-go endpoint ``base_url`` names, ``https://<host>/compatible-mode/v1`` with the host in lower
    case, else '': the spellings ``is_qwencloud_payg`` accepts for one endpoint differ only by surrounding blanks, a
    final ``/`` and the letter case of scheme and host (``qwenCloudAddress`` gives the same). A profile row is saved
    in this form, so the address its key is bound to is the one its client sends to."""
    if not is_qwencloud_payg(base_url):
        return ""
    host = urlsplit(base_url.strip(_JS_TRIM)).netloc.lower()
    return f"https://{host}/compatible-mode/v1"


def is_qwencloud_row(row: Mapping[str, Any] | None) -> bool:
    """A row that carries the profile: a named compatible key chosen as QwenCloud's. Its kind is read as
    ``provider_connections.find_row`` reads it, without surrounding blanks: a row found as compatible is judged so."""
    return (isinstance(row, Mapping) and str(row.get("kind") or "").strip() == KIND
            and str(row.get("profile") or "").strip().lower() == PROFILE)


def profile_error(word: Any) -> str:
    """Why a row's ``profile`` word is no choice, or '': a blank one is none."""
    return "" if isinstance(word, str) and word.strip().lower() in ("", PROFILE) else f"profile must be {PROFILE}"


def qwencloud_row_error(row: Mapping[str, Any]) -> str:
    """Why a row's ``profile`` may not be saved (``provider_connections.normalize_connections``), or ''."""
    word = row.get("profile")
    if error := profile_error(word):
        return error
    if not word.strip():
        return ""
    if row.get("kind") != KIND:
        return f"profile {PROFILE} belongs to an OpenAI-compatible key"
    if not is_qwencloud_payg(row.get("base_url")):
        return (f"QwenCloud needs a pay-as-you-go Base URL, https://<region>.{HOST}/compatible-mode/v1, where the "
                f"region is {', '.join(PAYG_REGIONS)}")
    return ""


def canonical_row(row: Mapping[str, Any]) -> dict:
    """A row as saved: a profile row's word in lower case at its canonical address; a blank word is no profile."""
    if not str(row.get("profile") or "").strip():
        return {key: value for key, value in row.items() if key != "profile"}
    return {**row, "profile": PROFILE, "base_url": qwencloud_address(row.get("base_url"))}


def qwencloud_key_moves(before: Mapping[str, Any] | None, after: Mapping[str, Any] | None) -> bool:
    """Whether a kept key would serve another profile or endpoint than it was saved for, either row being a profile
    row (two rows of ``kind``/``provider``, ``profile`` and ``base_url``, saved and drafted): a QwenCloud key works
    only where it was created, so it travels only re-entered, and no other key becomes QwenCloud's by a later choice.
    A draft address that is no pay-as-you-go one is the save's own refusal (``qwencloud_row_error``), not a move."""
    def profiled(row: Mapping[str, Any] | None) -> bool:
        return bool(row) and is_qwencloud_row({**row, "kind": row.get("kind") or row.get("provider")})

    old, new = profiled(before), profiled(after)
    if not (old or new):
        return False
    if old != new:
        return True
    target = qwencloud_address((after or {}).get("base_url"))
    return bool(target) and target != qwencloud_address((before or {}).get("base_url"))


def target_profile(provider: Any, get: Any, connection: str = "") -> dict:
    """What a resolved target carries of its named row's profile (``llm_routing.resolve_target``): ``get`` reads the
    row, judged by ``is_qwencloud_row`` alone, whose address ``provider_connections.connection_values`` gives in
    canonical form or refuses; a target that would send elsewhere is refused here too. Its requests follow no
    redirect: a pay-as-you-go key is sent to that one endpoint, never to another host or region."""
    if not connection or not is_qwencloud_row({"kind": provider, "profile": get("profile", "")}):
        return {}
    base_url = get("base_url", "")
    if not base_url or qwencloud_address(base_url) != base_url:
        from ouroboros.llm_attempt import ConnectionUnavailable

        raise ConnectionUnavailable(f"{KIND}@{connection}", "not_a_qwencloud_endpoint")
    return {"profile": PROFILE, "follow_redirects": False}


def is_qwencloud_target(target: Mapping[str, Any] | None) -> bool:
    """A resolved send's target on a profile row: every request-side rule below reads this alone."""
    return isinstance(target, Mapping) and target.get("provider") == KIND and target.get("profile") == PROFILE


# The Chat API's ``max_completion_tokens`` "Supported models" for the Qwen families (openapi-openai-chat, read
# 2026-12-08): Qwen-Max 3.7 and later, Qwen-Plus and Qwen-Flash 3.5 and later. Thinking is on by default for them
# (qwen3.8-flash: thinking guide), where the deprecated ``max_tokens`` refuses values above 32768 with 400 and
# limits only the answer; ``max_completion_tokens`` bounds reasoning and answer together. Checked: qwen3.8-flash.
_MODERN_FROM = {"max": (3, 7), "plus": (3, 5), "flash": (3, 5)}
_QWEN_ID = re.compile(r"qwen(\d+)(?:\.(\d+))?-(max|plus|flash)(?:-[0-9a-z-]+)?")


def qwencloud_completion_tokens(target: Mapping[str, Any] | None, model: Any) -> bool:
    """Whether a send to ``model`` on a profile row carries its token limit as ``max_completion_tokens`` (the same
    budget Ouroboros sends elsewhere as ``max_tokens``)."""
    found = _QWEN_ID.fullmatch(str(model or "").strip().lower())
    if not found or not is_qwencloud_target(target):
        return False
    major, minor, family = int(found.group(1)), int(found.group(2) or 0), found.group(3)
    return (major, minor) >= _MODERN_FROM[family]


# The same reference's ``reasoning_effort`` lists none..max for every model it documents and errors on any other
# value; ``max`` is each model's top (qwen3.8-flash maps high/xhigh/max to xhigh; deepseek-v4.1-flash maps ultra to
# max itself), so Ouroboros's ``ultra`` goes as ``max``. Explicit-cache ``ttl`` is listed only for these models; the
# others get the plain marker the docs describe, with the default 5 minutes.
_CACHE_TTL_MODELS = frozenset({"qwen4-max", "qwen4-35b-a3b", "kimi-k3.1-pro", "kimi-k3"})


def qwencloud_effort(target: Mapping[str, Any] | None, effort: str) -> str:
    return "max" if effort == "ultra" and is_qwencloud_target(target) else effort


def qwencloud_drops_cache_ttl(target: Mapping[str, Any] | None) -> bool:
    model = str((target or {}).get("resolved_model") or "").strip().lower()
    return is_qwencloud_target(target) and model not in _CACHE_TTL_MODELS


# Its error reference (api-reference/preparation/error-messages, read 2026-12-08): 429 ``insufficient_quota`` is the
# token-rate quota (TPS/TPM) of Rate limits, not money; ``Arrearage`` (400, overdue payment or insufficient balance)
# and ``PostpaidBillOverdue`` (429) are its billing refusals. Elsewhere ``insufficient_quota`` stays money as before.
_BILLING_CODES = frozenset({"arrearage", "postpaidbilloverdue"})


def qwencloud_refusal(status: Any, codes: Iterable[Any]) -> tuple[str, str]:
    """``("billing" | "rate", the code as sent)`` for an answer of QwenCloud's endpoint its reference reads otherwise
    than the shared tables, else ``("", "")``. Its caller knows the answer came from a profile row's send."""
    named = [(str(code).strip(), str(code).strip().lower()) for code in codes if code is not None]
    billing = next((code for code, low in named if low in _BILLING_CODES), "")
    rate = next((code for code, low in named if low == "insufficient_quota"), "") if status == 429 else ""
    return ("billing", billing) if billing else ("rate", rate) if rate else ("", "")


def qwencloud_test_reason(target: Mapping[str, Any] | None, status: Any, code: str, error_type: str) -> str:
    """Provider Test's reason for a profile row's answer its reference reads otherwise than the shared table, else ''."""
    if not is_qwencloud_target(target):
        return ""
    return {"billing": "No credits", "rate": "Rate limited"}.get(qwencloud_refusal(status, (code, error_type))[0], "")


def mark_qwencloud_attempt(exc: BaseException, target: Mapping[str, Any]) -> None:
    """Mark a failed send's own exception when its target is a profile row, so the task's classifier
    (``loop_llm_call.classify_llm_exception``) reads that answer by its reference; a fallback's other targets raise
    their own exceptions, unmarked."""
    if is_qwencloud_target(target):
        try:
            exc.qwencloud_attempt = True  # type: ignore[attr-defined]
        except Exception:
            pass


def qwencloud_client_class(base):
    """``base`` for a profile row's target: its requests carry the route's own headers and key and nothing the SDK
    read from its environment. The SDK lays ``OPENAI_CUSTOM_HEADERS`` over its own ``Authorization`` (the same case
    replaces the key, another case sends both) and adds ``OPENAI_ORG_ID``/``OPENAI_PROJECT_ID``; ``copy()`` and
    ``with_options()`` read them again, so every construction here drops them. A client whose HTTP client would
    follow a redirect is refused as it is built, before any request (``target_profile``)."""
    cached = _CLIENT_CLASSES.get(base)
    if cached is None:
        class QwenCloud(base):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                if getattr(self._client, "follow_redirects", True):
                    raise RuntimeError("QwenCloud's client must not follow redirects; nothing was sent")
                self.organization = self.project = None
                self._custom_headers = dict(kwargs.get("default_headers") or {})

        cached = _CLIENT_CLASSES[base] = QwenCloud
        cached.__name__ = cached.__qualname__ = f"QwenCloud{base.__name__}"
    return cached


_CLIENT_CLASSES: dict[Any, Any] = {}
