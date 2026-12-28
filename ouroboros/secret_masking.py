"""Settings/MCP placeholders and secret redaction for diagnostic projections.

Each placeholder reader recognizes only a shape emitted by its matching
producer. Keeping the small mechanical contract here prevents a display
placeholder from being persisted without treating arbitrary values ending in
``...`` as secrets to erase. Known token and PEM patterns belong to stored
diagnostic projections; file-tool results preserve their source content.
"""

from __future__ import annotations

import base64
import bisect
import json
import os
import re
from typing import Any, Callable, Collection, Dict, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from ouroboros.utils import OUROBOROS_INVITE_PATTERN

# Credentials the Settings API answers a GET with a PLACEHOLDER instead of the
# stored value. The same set gates the read-side repair in
# ``config.load_settings`` and the write-side merge in
# ``gateway.settings._merge_settings_payload``.
MASKED_SECRET_SETTING_KEYS = frozenset(
    {
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_COMPATIBLE_API_KEY",
        "CLOUDRU_FOUNDATION_MODELS_API_KEY",
        "GIGACHAT_CREDENTIALS",
        "GIGACHAT_PASSWORD",
        "ANTHROPIC_API_KEY",
        "MINIMAX_API_KEY",
        "DEEPSEEK_API_KEY",
        "ZAI_API_KEY",
        "AIMLAPI_API_KEY",
        "GITHUB_TOKEN",
        "OUROBOROS_NETWORK_PASSWORD",
    }
)

CONFIGURED_SECRET_PLACEHOLDER = "***set***"
MCP_RESPONSE_ONLY_FIELDS = frozenset({"auth_configured"})

PASSWORD_SECRET_SETTING_KEYS = frozenset(
    {
        "OUROBOROS_NETWORK_PASSWORD",
        "GIGACHAT_PASSWORD",
        "GIGACHAT_CREDENTIALS",
    }
)

_CUSTOM_SECRET_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")


UNVERIFIED_SETTING_REFERENCE = "[MASKED: not a verified setting name]"
PROCESS_SETTING_TOOLS = frozenset({"run_command", "run_script", "start_service", "verify_and_record"})
_SETTING_REFERENCE_FIELDS = ("env_from_settings", "secret_files_from_settings")


def opaque_argument(tool: str, arguments: Any, key: Any) -> str:
    """The mask a call's TOOL gives one of its top-level arguments: ``"form_value"`` (the text a browser fill types),
    ``"setting_references"`` (a process call's map naming Settings), else ``""``. The one owner of these field rules:
    the checker's copy (``safety._redact_secrets_in_arguments``) and each copy a call keeps or previews
    (``redact_call_projection``) apply them, so no field name tells a copy what such a value is; the call executes
    with its arguments as they were."""
    if not isinstance(arguments, dict) or key not in opaque_field_names(tool):
        return ""
    if tool == "browser_action":
        return "form_value" if str(arguments.get("action") or "").strip().lower() == "fill" else ""
    return "setting_references"


def opaque_field_names(tool: str) -> Tuple[str, ...]:
    """The top-level argument names ``opaque_argument`` can mask for this tool."""
    if tool == "browser_action":
        return ("value",)
    return _SETTING_REFERENCE_FIELDS if tool in PROCESS_SETTING_TOOLS else ()


def unique_shown_key(taken: Dict[str, Any], name: str) -> str:
    """``name``, or ``name#2``, ``name#3``... when an earlier key of the same map is already shown so."""
    unique, number = name, 2
    while unique in taken:
        unique, number = f"{name}#{number}", number + 1
    return unique


def masked_form_value(value: Any) -> Any:
    """A typed form value as a copy shows it: its length, never its text."""
    if value in (None, "", 0, False):
        return value
    return f"[MASKED_FORM_VALUE: {len(value)} chars]" if isinstance(value, str) else "[MASKED_FORM_VALUE]"


def masked_setting_references(value: Any, names: Collection[str], *, key: Callable[[Any], Any],
                              name: Callable[[str], str] = str) -> Tuple[Any, int]:
    """``(shown map, references hidden)``: each environment or file key as ``key`` shows it (two shown alike stay two),
    a reference named only when ``names`` holds it (as ``name`` shows it); any other value, or a map that is not one,
    is ``UNVERIFIED_SETTING_REFERENCE`` without an echo (a credential pasted where a name belongs)."""
    if not isinstance(value, dict):
        return UNVERIFIED_SETTING_REFERENCE, 1
    out: Dict[Any, Any] = {}
    hidden = 0
    for field_name, reference in value.items():
        known = isinstance(reference, str) and reference in names
        hidden += not known
        out[unique_shown_key(out, key(field_name))] = name(reference) if known else UNVERIFIED_SETTING_REFERENCE
    return out, hidden


def is_custom_secret_setting_key(key: Any, *, known_setting_keys: Collection[str]) -> bool:
    """Whether ``key`` is an owner-defined top-level Settings secret."""
    text = str(key or "").strip()
    return (
        bool(_CUSTOM_SECRET_KEY_RE.fullmatch(text))
        and text not in known_setting_keys
        and not text.startswith("OUROBOROS_")
    )


def _configured_secret_pairs(*, strict: bool) -> set[Tuple[str, str]]:
    """Collect configured ``(name, value)`` secret pairs from Settings, typed connections, and MCP servers."""
    from ouroboros.config import SETTINGS_DEFAULTS, load_settings
    from ouroboros.gateway.secret_rows import typed_connection_secret_fields
    from ouroboros.utils import is_credential_header_name

    settings = load_settings(strict=strict)
    if not isinstance(settings, dict):
        return set()
    pairs = {(k, v) for k, v in settings.items() if isinstance(v, str) and (
        k in MASKED_SECRET_SETTING_KEYS or is_custom_secret_setting_key(k, known_setting_keys=SETTINGS_DEFAULTS))}
    pairs.update(typed_connection_secret_fields(settings.get("OUROBOROS_CONNECTIONS")))
    for server in settings.get("MCP_SERVERS") or ():
        if not isinstance(server, dict):
            continue
        if isinstance(token := server.get("auth_token"), str):
            pairs.add(("auth_token", token))
        headers = server.get("headers")
        if isinstance(headers, dict):
            auth_header = str(server.get("auth_header") or "").casefold() if server.get("auth_token") else ""
            pairs.update((k, v) for k, v in headers.items() if isinstance(v, str)
                         and (is_credential_header_name(k) or str(k).casefold() == auth_header))
        url = str(server.get("url") or "")
        if url != mask_mcp_url(url):
            pairs.add(("url", url))
    return pairs


_NON_SECRET_LOCAL_PLACEHOLDERS = frozenset({
    "ollama", "lmstudio", "lm-studio", "vllm", "local", "localhost",
    "not-needed", "none", "empty", "dummy", "default", "placeholder", "changeme",
})
_PAT_USERNAME_SENTINEL_PASSWORDS = frozenset({
    "x-oauth-basic", "x-access-token", "oauth2", "token", "blank",
})


_MIN_SECRET_LENGTH = 6


def configured_secret_values(*, min_len: int = _MIN_SECRET_LENGTH, strict: bool = False) -> Tuple[str, ...]:
    """Configured values for redaction. With strict=True an unreadable inventory raises instead of looking empty.

    Shares the exact secret inventory with ``installation_secret_bytes`` (top-level secrets,
    ``OUROBOROS_CONNECTIONS`` typed fields, MCP ``auth_token``/credential headers, and MCP URL
    credentials including percent-decoded forms), while skipping local stub tokens like
    ``ollama`` so bare substring masking never blinds the Supervisor.
    """
    try:
        pairs = _configured_secret_pairs(strict=strict)
    except Exception:
        if strict:
            raise
        return ()
    return diagnostic_secret_values(pairs, min_len=min_len)


def diagnostic_secret_values(pairs: Collection[Tuple[str, str]], *, min_len: int = _MIN_SECRET_LENGTH) -> Tuple[str, ...]:
    """Filter secret fields from the caller's snapshot without reading Settings again."""
    from urllib.parse import unquote

    def _add(raw: Any) -> None:
        if not isinstance(raw, str):
            return
        stripped = raw.strip()
        if len(stripped) < min_len or stripped == CONFIGURED_SECRET_PLACEHOLDER:
            return
        if stripped.lower() in _NON_SECRET_LOCAL_PLACEHOLDERS:
            return
        values.add(stripped)  # trimmed, as a command carries it: a value saved with a final newline is the same secret

    values: set[str] = set()
    for key, val in pairs:
        if not isinstance(val, str):
            continue
        stripped = val.strip()
        if not stripped or stripped == CONFIGURED_SECRET_PLACEHOLDER:
            continue
        if key == "url":
            try:
                parsed = urlsplit(val)
                # Redact password; also redact username when password is absent or a PAT sentinel (e.g. x-oauth-basic).
                creds = []
                if parsed.password:
                    creds.append(parsed.password)
                if parsed.username and (not parsed.password or parsed.password.lower() in _PAT_USERNAME_SENTINEL_PASSWORDS):
                    creds.append(parsed.username)
                for cred in creds:
                    _add(cred)
                    _add(unquote(cred))
            except ValueError:
                pass
            _add(val)
        else:
            _add(val)
    return tuple(sorted(values))


def installation_secret_bytes():
    """Each configured secret beside its own setting name, as the settings file writes it (``"NAME": "value"``,
    also compact, ASCII-escaped, or quoted inside a JSON string): a copy of that file, or of its connection or MCP
    section, carries these bytes, while a report that only mentions a value (a local server's key may be
    ``ollama``) does not. Other forms (an env line, a printed bare value) are not a copy of the file."""
    pairs = _configured_secret_pairs(strict=True)
    written = {json.dumps(k, ensure_ascii=ascii_only) + separator + json.dumps(v, ensure_ascii=ascii_only)
               for k, v in pairs if v.strip() and v != CONFIGURED_SECRET_PLACEHOLDER
               for ascii_only in (False, True) for separator in (": ", ":")}
    # A copy quoted inside a JSON string (a JSONL log or a tool result that read the file) is escaped once more.
    return {form.encode() for pair in written for form in (pair, json.dumps(pair)[1:-1])}


class SecretScan:
    """A binary stream sink matching configured values even across copy chunks."""
    def __init__(self, values, sink=None):
        self.sink = sink
        self.values = values
        self.overlap = max(map(len, values), default=1) - 1
        self.tail = b""
        self.found = False
        self.size = 0

    @property
    def name(self):
        """The wrapped destination's name: code that reads the copy's target sees the real file."""
        return getattr(self.sink, "name", "")

    def write(self, data):
        self.size += len(data)
        if self.values and not self.found:
            chunk = self.tail + data
            self.found = any(value in chunk for value in self.values)
            self.tail = chunk[-self.overlap:] if self.overlap else b""
        if self.sink is not None and not self.found:
            self.sink.write(data)
        return len(data)

    def read_from(self, handle):
        while data := handle.read(1 << 20):
            self.write(data)
        return self.found


def mask_prefixed_secret(value: Any, *, visible_chars: int) -> str:
    """Mask a token, retaining the prefix used by its calling surface. Outer whitespace takes no part in it."""
    text = str(value or "")
    if not text:
        return ""
    text = text.strip()
    return text[:visible_chars] + "..." if len(text) > visible_chars else "***"


def redact_known_values(value: Any, secrets: Collection[str]) -> Any:
    """Project explicit process secrets, including their JSON-escaped echoes.

    Only diagnostic copies pass through this seam; process env and arguments
    retain their exact values. Replace in one pass so one secret cannot alter
    another's replacement, and preserve non-string payload types.
    """
    echoes = known_value_echoes(secrets)
    if not echoes:
        return value
    pattern = _value_matcher(echoes)

    def project(item: Any) -> Any:
        if isinstance(item, str):
            return pattern.sub(lambda _match: "***", item)
        if isinstance(item, dict):
            return {key: project(child) for key, child in item.items()}
        if isinstance(item, list):
            return [project(child) for child in item]
        return item

    return project(value)


def known_value_echoes(secrets: Collection[str]) -> set:
    """Every echo of a selected value the matcher masks: the value, its CRLF-expanded form, its JSON-escaped echo.

    Text streams may expand LF to CRLF (including an existing CRLF), while universal-newline readers fold CRLF and CR
    back to LF, including after expansion. Complete echoes only: splitting a secret into lines would also erase
    unrelated ordinary values."""
    return {
        variant for secret in secrets if secret
        for raw_echo in (secret, secret.replace("\n", "\r\n"))
        for echo in (raw_echo, raw_echo.replace("\r\n", "\n").replace("\r", "\n"))
        for variant in (
            echo, json.dumps(echo, ensure_ascii=True)[1:-1],
            json.dumps(echo, ensure_ascii=False)[1:-1],
        )
    }


def _value_matcher(echoes: Collection[str]) -> re.Pattern:
    """One alternation over the echoes, longest first, so a value nesting inside another matches whole."""
    return re.compile("|".join(re.escape(item) for item in sorted(echoes, key=len, reverse=True)))


SELECTED_VALUE_MASK = "***"


class MaskingFailed(RuntimeError):
    """A composed mask could not complete: the text may be neither shown nor persisted (``code``)."""

    code = "masking_failed"


def _append_span(spans, start, end):
    """Extend a sorted union of overlapping occurrences. Adjacent masks stay separate."""
    if spans and start < spans[-1][1]:
        spans[-1] = spans[-1][0], max(spans[-1][1], end)
    else:
        spans.append((start, end))


def selected_value_walk(text: str, secrets: Collection[str]) -> Optional["MaskWalk"]:
    """A walk over ``text`` keeping the selected values' occurrences in view, or None when none occurs in it.

    Only the positions a variant can begin at are scanned, and every one is tried, so a value starting inside another
    value's occurrence is found too; overlapping occurrences become one span."""
    echoes = known_value_echoes(secrets)
    if not any(echo in text for echo in echoes):
        return None
    beginnings = re.compile("[" + re.escape("".join(sorted({echo[0] for echo in echoes}))) + "]")
    matcher, spans = _value_matcher(echoes), []
    for candidate in beginnings.finditer(text):
        match = matcher.match(text, candidate.start())
        if match is not None:
            _append_span(spans, *match.span())
    return MaskWalk(text, spans) if spans else None


def _merged_spans(spans):
    out = []
    for start, end in sorted(spans):
        _append_span(out, start, end)
    return out


def _crossing_spans(text, secrets, edits):
    """Where a current value can cross a previous replacement, in the masked field's coordinates.

    Each step records only (start, end, replacement length). Restore the widths in reverse order,
    filling the gaps with an unknown character that cannot occur in a UTF-8 source. A literal ***
    stays literal. A value may start or end inside a gap, or span several. Every visible character
    must agree. We cannot disambiguate matches differing only under a mask.
    """
    unknown = "\ud800"
    for step in reversed(edits):
        parts, before, after = [], 0, 0
        for start, end, size in step:
            at = after + start - before
            parts.extend((text[after:at], unknown * (end - start)))
            before, after = end, at + size
        text = "".join(parts + [text[after:]])

    hits = []
    values = known_value_echoes(secrets)
    previous = 0
    for gap in re.finditer(unknown + "+", text):
        left, right = gap.span()
        for value in values:
            width = len(value)
            last = min(right, len(text) - width + 1)
            # Start in the preceding visible run, or inside the gap and reach its far side.
            for first, stop in ((max(previous, left - width + 1), min(left, last)),
                                (max(left, right - width + 1), last)):
                for at in range(first, stop):
                    if at < left and (text[at] != value[0] or not value.startswith(text[at:left])):
                        continue
                    if all(text[i] == unknown or text[i] == value[i - at] for i in range(right, at + width)):
                        hits.append((at, at + width))
        previous = right
    spans = _merged_spans(hits)
    for step in edits:
        spans = _remapped_spans(spans, step)
    return spans


def call_mask_walk(text: str, secrets: Collection[str], *, prior=(), record=None) -> "MaskWalk":
    """The walk over one text of a tool CALL (the checker's, card's, notice's or retained copy): always a walk, with or
    without an occurrence, and one whose rules keep the ordinary text they re-emit beside a masked value (a header
    name, a URL scheme, a key), so the call stays readable around the mask. Pass an empty list as
    ``record`` to retain the positions and widths for a later walk on the result (``prior``)."""
    found = selected_value_walk(text, secrets)
    spans = found.spans if found else []
    if prior and secrets:
        spans = _merged_spans([*spans, *_crossing_spans(text, secrets, prior)])
    return MaskWalk(text, spans, keeps_framing=True, record=record)


def _changed_core(start: int, original: str, replacement: str) -> Tuple[int, int, int]:
    """The ``(start, end, replacement length)`` a rule really changed: the text both sides share at either end is the
    original's own, unchanged, so a value's occurrence reaching into it keeps its place there."""
    head = len(os.path.commonprefix((original, replacement)))
    tail = len(os.path.commonprefix((original[head:][::-1], replacement[head:][::-1])))
    return start + head, start + len(original) - tail, len(replacement) - head - tail


def _remapped_spans(spans: Sequence[Tuple[int, int]], matches: Sequence[Tuple[int, int, int]]) -> List[Tuple[int, int]]:
    """``spans`` in the text those ``(start, end, replacement length)`` matches produced, by the lengths actually used:
    an unchanged segment keeps its distance from every real replacement before it, and a span a match meets keeps its
    whole extent and swallows that match's real replacement, so no byte of the replacement's own text is attributed to
    it."""
    if not matches:
        return list(spans)
    starts = [start for start, _end, _length in matches]
    ends = [end for _start, end, _length in matches]
    lengths = [length for _start, _end, length in matches]
    shift = [0]
    for start, end, length in matches:
        shift.append(shift[-1] + length - (end - start))
    out: List[Tuple[int, int]] = []
    for start, end in spans:
        first = bisect.bisect_right(ends, start)
        if first < len(matches) and starts[first] < end:
            last = bisect.bisect_left(starts, end) - 1
            begin = (starts[first] if start > starts[first] else start) + shift[first]
            finish = starts[last] + shift[last] + lengths[last] if end <= ends[last] else end + shift[last + 1]
        else:
            begin, finish = start + shift[first], end + shift[first]
        _append_span(out, begin, finish)
    return out


class MaskWalk:
    """One text walked through the conventional redaction rules with the selected values' occurrences kept in view.

    ``spans`` are those occurrences in the CURRENT text's coordinates. ``substitute`` applies one rule and remaps
    them by the match and replacement lengths actually used, so a replacement after an earlier length change cannot
    misattribute an occurrence. A match that meets an occurrence makes that occurrence's span swallow the match's WHOLE
    replacement — the marker it emitted, a kept scheme, key or suffix included — so no byte of that replacement is
    attributed to the occurrence and none of it survives ``finish``. ``finish`` renders each remaining occurrence
    once; a text this walk did not produce refuses (``MaskingFailed``). ``keeps_framing`` (``call_mask_walk``) narrows
    each match to what its rule changed; an occurrence still keeps its whole extent."""
    def __init__(self, text: str, spans: Sequence[Tuple[int, int]], *, keeps_framing: bool = False, record=None):
        self.text = text
        self.spans = list(spans)
        self.keeps_framing = keeps_framing
        self.record = record

    def _remap(self, changes):
        if changes and self.record is not None:
            self.record.append(changes)
        self.spans = _remapped_spans(self.spans, changes)

    def substitute(self, pattern: re.Pattern, repl: Any, text: str) -> str:
        """``pattern`` applied once over ``text`` (this walk's own current text, as the caller holds it).

        The rule emits its own, unmodified replacement, and those bytes ARE this stage's text: every intermediate text
        is exactly the ordinary conventional result for its stage, and the masking stays for ``finish``. Only the span
        arithmetic follows the real lengths — an occurrence a match meets keeps its whole extent and takes that match's
        replacement with it, which ``finish`` renders as one mask."""
        if text != self.text:
            raise MaskingFailed("the selected-value walk was handed a text it did not produce")
        if not self.spans and self.record is None:
            self.text = pattern.sub(repl, text)
            return self.text
        matches: List[Tuple[int, int, int]] = []

        def replacement(match: Any) -> str:
            out = repl(match) if callable(repl) else match.expand(repl)
            if out == match.group(0):   # a rule that re-emits its own match unchanged changed nothing here either
                return out
            matches.append(_changed_core(match.start(), match.group(0), out) if self.keeps_framing
                           else (match.start(), match.end(), len(out)))
            return out

        produced = pattern.sub(replacement, text)
        self._remap(matches)
        self.text = produced
        return produced

    def splice(self, edits: Sequence[Tuple[int, int, str]], text: str) -> str:
        """``text`` with a scanner's own ordered, disjoint ``(start, end, replacement)`` edits, its spans kept as
        ``substitute`` keeps them: for a rule no single expression states."""
        if text != self.text:
            raise MaskingFailed("the selected-value walk was handed a text it did not produce")
        parts, position = [], 0
        for start, end, replacement in edits:
            parts.extend((text[position:start], replacement))
            position = end
        self._remap([(start, end, len(new)) for start, end, new in edits])
        self.text = "".join(parts + [text[position:]])
        return self.text

    def finish(self, text: str) -> str:
        """``text`` (this walk's own produced text) with every remaining occurrence rendered as one mask."""
        if text != self.text:
            raise MaskingFailed("the selected-value walk was handed a text it did not produce")
        if self.spans and self.record is not None:
            self.record.append([(start, end, len(SELECTED_VALUE_MASK)) for start, end in self.spans])
        parts, position = [], 0
        for start, end in self.spans:
            if end <= position:
                continue
            parts.extend((text[position:start], SELECTED_VALUE_MASK))
            position = end
        return "".join(parts + [text[position:]])


def mask_settings_secret(key: Any, value: Any) -> str:
    """Return the Settings GET placeholder for one top-level secret."""
    if str(key or "") in PASSWORD_SECRET_SETTING_KEYS:
        return CONFIGURED_SECRET_PLACEHOLDER if str(value or "").strip() else ""
    return mask_prefixed_secret(value, visible_chars=8)


def _looks_prefixed_mask(value: Any, *, visible_chars: int) -> bool:
    text = str(value or "").strip()
    return len(text) == visible_chars + 3 and text.endswith("...")


def legacy_prefix_echo(value: Any, current: Any) -> bool:
    """Older Settings counted leading spaces among eight characters. Single-line inputs also drop CR and LF.
    Leave ordinary eight-character masks to their usual handler.
    Only compare with this field's saved value on input. On disk the same text may itself be a secret."""
    if not isinstance(current, str) or len(current) <= 8 or _looks_prefixed_mask(value, visible_chars=8):
        return False
    old = current[:8] + "..."
    return value == old or value == old.replace("\r", "").replace("\n", "")


def looks_masked_settings_secret(key: Any, value: Any, *, current: Any = None) -> bool:
    """Recognize only the placeholder emitted for this Settings key class."""
    text = str(value or "").strip()
    if text == CONFIGURED_SECRET_PLACEHOLDER:
        return True
    if str(key or "") in PASSWORD_SECRET_SETTING_KEYS:
        return False
    return text == "***" or _looks_prefixed_mask(text, visible_chars=8) or legacy_prefix_echo(value, current)


def looks_masked_mcp_secret(value: Any) -> bool:
    """Recognize the short status and longer Settings MCP token masks."""
    text = str(value or "").strip()
    return text == "***" or _looks_prefixed_mask(text, visible_chars=4) or _looks_prefixed_mask(text, visible_chars=8)



def mask_mcp_url(value: Any) -> str:
    """Mask URL userinfo for the editable Settings surface, preserving its address."""
    text = str(value or "")
    try:
        authority = urlsplit(text).netloc
    except ValueError:
        # A malformed saved address remains editable without exposing credentials.
        return CONFIGURED_SECRET_PLACEHOLDER if "@" in text else text
    _userinfo, separator, host = authority.rpartition("@")
    return text.replace(authority, "***@" + host, 1) if separator else text


def rehydrate_mcp_url(value: Any, current_value: Any) -> str:
    """Restore only the exact mask of this server's current URL.

    A changed address with a placeholder has no newly supplied credentials;
    remove the placeholder, never carry the old userinfo to a different target.
    A real new userinfo or an explicit URL without it is kept as supplied.
    """
    text, current = str(value or ""), str(current_value or "")
    if text == CONFIGURED_SECRET_PLACEHOLDER:
        return current if current and mask_mcp_url(current) == text else ""
    try:
        authority = urlsplit(text).netloc
    except ValueError:
        return text  # a new invalid address is the ordinary config validator's input
    userinfo, separator, host = authority.rpartition("@")
    if not separator or userinfo != "***":
        return text
    if current and mask_mcp_url(current) == text:
        return current
    return text.replace(authority, host, 1)

def looks_masked_secret(value: Any) -> bool:
    """Compatibility union of the exact placeholder shapes this module emits."""
    text = str(value or "").strip()
    return text == CONFIGURED_SECRET_PLACEHOLDER or looks_masked_mcp_secret(text)


# JSON Schema words that redaction and schema presentation share (``redaction._redact_any``,
# ``mcp_schema.wrap_schema_text``): a name map's keys name parameters or definitions, never credentials;
# a subschema says what it accepts by at least one kind keyword; notes describe it and hold no instance data.
SCHEMA_MAPS = frozenset({"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"})
SCHEMA_ARRAYS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
SCHEMA_KINDS = frozenset({"type", "$ref", "enum", "const"}) | SCHEMA_ARRAYS
SCHEMA_NOTES = frozenset({"type", "$ref", "title", "description", "format"})


# Well-known entropy token formats (SSOT; ``redaction`` reuses this list
# for forensic redaction). File-tool results do not apply these patterns.
SECRET_TOKEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9_\-./+=]{16,}")),
    ("basic_auth", re.compile(r"(?i)\bBasic\s+[A-Za-z0-9+/=]{16,}")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{30,})\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("openrouter_key", re.compile(r"\bsk-or-[A-Za-z0-9\-]{20,}\b")),
    ("openai_project_key", re.compile(r"\bsk-(?:proj|svcacct|admin)-[A-Za-z0-9_\-]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b")),
    ("groq_key", re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("stripe_key", re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{20,}\b")),
    # The leading \b never matched the real Telegram URL form ``/bot<id>:<secret>/``
    # ("bot" and the digits are both word chars — no boundary), so the pattern
    # silently missed the exact secret it was written for (v6.70.0 fix).
    ("telegram_bot_token", re.compile(r"(?:(?<=bot)|\b)[0-9]{8,}:[A-Za-z0-9_\-]{20,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b")),
    # A linked-Ouroboros invitation (``peer_links.INVITE_PREFIX`` / ``INVITE_V2_PREFIX``) carries its one-time token in its body.
    ("ouroboros_invite", re.compile(OUROBOROS_INVITE_PATTERN)),
    (
        "url_credentials",
        re.compile(r"(?i)(?<![a-z0-9+.-])([a-z][a-z0-9+.-]{0,31}://)([^/@\s:]+):([^/@\s]+)@"),
    ),
)

# A PEM private-key block for retained diff projections, including an
# unterminated final block. Source file reads never apply this expression.
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY[A-Z0-9 ]*-----"
    r"(?:.*?-----END [A-Z0-9 ]*PRIVATE KEY[A-Z0-9 ]*-----|.*\Z)",
    re.DOTALL,
)

# Bounded PEM/OpenSSH/PGP private-key matchers for Safety Supervisor prompts/ledger:
# separate raw-newline, escaped-newline, and space-joined expressions guarantee uniform
# newline style by construction (preventing mixed-newline collapse), accept arbitrary key
# lengths (1,200+ line rewraps and multi-packet GPG keyrings), disallow interior spaces
# on multi-line body lines, require uniform blockquote (`>`) or unified-diff (`+`/`-`)
# line prefixes, and handle CR-only (`\r`/`\\r`) or space-joined bodies.
_RAW_PEM_PRIVATE_KEY_RE = re.compile(
    r"(?<![ \t>])(?P<pem_begin>(?P<pem_q>[ \t>]*)[+-]?-----BEGIN (?P<pem_kind>[A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?)-----)[ \t]*(?P<pem_nl>\r\n|\n|\r(?!\n))"
    r"(?P<pem_hdr>(?:[ \t>]*(?:[+-][ \t]*)?[A-Za-z0-9][A-Za-z0-9-]{0,31}:[^\r\n]{0,500}(?:\r\n|\n|\r(?!\n))){0,16}"
    r"(?:[ \t>]*(?:[+-][ \t]*)?(?:\r\n|\n|\r(?!\n))){0,2})"
    r"(?P<pem_body>(?:[ \t>]*-?[A-Za-z0-9+/=]+[ \t]*(?:\r\n|\n|\r(?!\n)))+)"
    r"(?P<pem_end>[ \t>]*[+-]?-----END (?P=pem_kind)-----)"
)
_ESC_PEM_PRIVATE_KEY_RE = re.compile(
    r"(?<![ \t>])(?P<pem_begin>(?P<pem_q>[ \t>]*)[+-]?-----BEGIN (?P<pem_kind>[A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?)-----)[ \t]*(?P<pem_nl>\\r\\n|\\n|\\r(?!\\n))"
    r"(?P<pem_hdr>(?:[ \t>]*(?:[+-][ \t]*)?[A-Za-z0-9][A-Za-z0-9-]{0,31}:(?:[^\r\n\\]|\\[^rn\r\n]){0,500}(?:\\r\\n|\\n|\\r(?!\\n))){0,16}"
    r"(?:[ \t>]*(?:[+-][ \t]*)?(?:\\r\\n|\\n|\\r(?!\\n))){0,2})"
    r"(?P<pem_body>(?:[ \t>]*-?[A-Za-z0-9+/=]+[ \t]*(?:\\r\\n|\\n|\\r(?!\\n)))+)"
    r"(?P<pem_end>[ \t>]*[+-]?-----END (?P=pem_kind)-----)"
)
_SPACED_PEM_PRIVATE_KEY_RE = re.compile(
    r"(?P<pem_begin>-----BEGIN (?P<pem_kind>[A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?)-----)[ \t]+"
    r"(?P<pem_body>[A-Za-z0-9+/=][A-Za-z0-9+/= \t]{30,}[A-Za-z0-9+/=])[ \t]+"
    r"(?P<pem_end>-----END (?P=pem_kind)-----)"
)
_PEM_LINE_SPLIT_RE = re.compile(r"\\r\\n|\\n|\\r|\r\n|\n|\r")
# A private-key header whose block never ends (output cut by a timeout or a byte cap), read only where the caller asks
# (one process stream as written), never in a call the checker reads. Its armor headers (``Proc-Type:``, ``DEK-Info:``,
# ``Comment:``) are skipped line by line, bounded as in the complete matchers above. ``diff`` is set when the BEGIN line
# is an added diff line: one ``+`` among indent and quote marks from the line's start (tried only there: one pass).
_PEM_PRIVATE_KEY_BEGIN_RE = re.compile(r"(?P<diff>(?:^|(?<=[\r\n])|(?<=\\[rn]))[ \t>]*\+[ \t>]*)?"
                                       r"-----BEGIN (?P<pem_kind>[A-Z0-9 ]{0,64}PRIVATE KEY(?: BLOCK)?)-----")
_CUT_PEM_HEADERS_RE = tuple(re.compile(
    rf"[ \t]*(?:{line})(?:[ \t>+-]{{0,16}}[A-Za-z0-9][A-Za-z0-9-]{{0,31}}:(?:{value}){{0,500}}(?:{line})){{1,16}}"
) for line, value in ((r"\r\n|\n|\r", r"[^\r\n]"), (r"\\r\\n|\\n|\\r", r"[^\r\n\\]|\\[^rn\r\n]")))
# One reading of a line for the whole cut-key scan, between raw or escaped line breaks: blank (indent, quote and diff
# marks alone), a body line (a prefix that shares no character with the armor, one run of armor characters, trailing
# blanks: one linear pass) or any other line. ``+`` is armor: a diff's added-line ``+`` counts in each body line
# alike, as the complete matchers read it. Only in a block whose BEGIN line is an added diff line (``framed``) is one
# ``+`` among a blank line's marks that line's own diff marker; a second ``+``, or one in any other block, is armor.
_CUT_PEM_BREAK_RE = re.compile(r"\r\n|\n|\r|\\r\\n|\\n|\\r")
_CUT_PEM_LINE_RE = tuple(re.compile(rf"[ \t>-]*{plus}|[ \t>-]*(?P<run>[A-Za-z0-9+/=]+)[ \t]*")
                         for plus in ("", r"(?:\+[ \t>-]*)?"))  # indexed by ``framed``
_CUT_PEM_JOIN_RE = re.compile(r"(?:[ \t>+-]|\r|\n|\\[rn])*")  # what lies between two lines of one masked group


def _cut_pem_lines(text: str, start: Optional[int], until: int) -> Iterator[Tuple[int, int, Optional[int]]]:
    """``(start, end, after)`` of each line from ``start`` (a line's start or the rest of a BEGIN line) up to
    ``until``; ``after`` is where the next line starts, ``None`` after the last one."""
    while start is not None:
        brk = _CUT_PEM_BREAK_RE.search(text, start, until)
        end, after = (brk.start(), brk.end()) if brk is not None else (until, None)
        yield start, end, after
        start = after


def _cut_pem_run(text: str, start: int, end: int, framed: bool) -> Tuple[int, int] | bool | None:
    """``text[start:end]`` read as a line of a key: the span of its armor run for a body line, ``None`` for a blank
    line, ``False`` for any other; ``framed`` when the key's BEGIN line is an added diff line."""
    line = _CUT_PEM_LINE_RE[framed].fullmatch(text, start, end)
    return False if line is None else line.span("run") if line.group("run") is not None else None


def _cut_private_keys(text: str) -> List[Tuple[int, int, str]]:
    """Ordered, disjoint ``(start, end, mask)`` edits for each private key in ``text`` whose block no complete matcher
    closed; one pass over the BEGIN lines. A key is recognized by the first line after its BEGIN line and headers that
    is not blank: a body line of 16 armor characters or more (the rest of the BEGIN line too), or, on a line of its
    own, one with short lines wrapped alike after it (``_wrapped_body``) or one the text ends inside. A path, a word, a
    count or a sentence there is no key's. Its extent is ``_cut_key_lines``."""
    begins, edits = list(_PEM_PRIVATE_KEY_BEGIN_RE.finditer(text)), []
    for index, begin in enumerate(begins):
        until = begins[index + 1].start() if index + 1 < len(begins) else len(text)
        framed = begin.group("diff") is not None
        kept = next((found.end() for pattern in _CUT_PEM_HEADERS_RE
                     if (found := pattern.match(text, begin.end(), until))), begin.end())
        for start, end, after in _cut_pem_lines(text, kept, until):
            if (first := _cut_pem_run(text, start, end, framed)) is not None:
                break
        if not first:
            continue  # blank lines alone, or another line first (a block a complete matcher masked included)
        width = first[1] - first[0]
        if not (width >= 16 or start > begin.end() and (
                end == len(text) or _wrapped_body(text, after, until, width, framed) >= 16)):
            continue
        groups: List[List[int]] = []
        for run_start, run_end in _cut_key_lines(text, first, after, begin.group("pem_kind"), until, framed):
            if groups and _CUT_PEM_JOIN_RE.fullmatch(text, groups[-1][1], run_start):
                groups[-1][1] = run_end  # the next line of the same run of body lines
            else:
                groups.append([run_start, run_end])
        for number, (start, end) in enumerate(groups):
            if number == 0:  # the first run keeps the BEGIN line's own line break, as a complete block does
                start = kept
                mask = ("[REDACTED_PRIVATE_KEY]" if text.endswith(("\n", "\r", r"\n", r"\r"), 0, kept)
                        else "\n[REDACTED_PRIVATE_KEY]")
            else:
                mask = "[REDACTED_PRIVATE_KEY]"
            edits.append((start, end, mask))
    return edits


def _cut_key_lines(text: str, first: Tuple[int, int], after: Optional[int], kind: str,
                   until: int, framed: bool) -> List[Tuple[int, int]]:
    """The body lines of a key whose first armor run is ``first`` (its next line starts at ``after``): every one up to
    its own END line, the next BEGIN (``until``) or the end of the text, whatever its width and whatever stands between.
    Blank and other lines (a sentence, a path, a cut marker, another writer's line) stay as written; a word or a digest
    alone on its line cannot be told from armor and goes with the key. A block its own END line closes with no other
    line inside is judged as the complete matchers judge one, whatever its shape: ``[]`` when its body is no key's."""
    spans, other = [first], False
    end_line = re.compile(rf"[ \t>+-]*?-----END {re.escape(kind)}-----[ \t]*")
    for start, end, _ in _cut_pem_lines(text, after, until):
        if end_line.fullmatch(text, start, end):
            body = "\n".join(text[left:right] for left, right in spans)
            return spans if other or _is_valid_pem_body(kind, body) else []
        run = _cut_pem_run(text, start, end, framed)
        if run:
            spans.append(run)
        elif run is False:
            other = True
    return spans


def _wrapped_body(text: str, after: Optional[int], until: int, width: int, framed: bool) -> int:
    """The armor characters of a short-wrapped body whose first line holds ``width`` of them (its next line starts at
    ``after``): the body lines after it, each filling that width (only a last one shorter), counted when at least two
    share it; 0 otherwise, so a listing or prose after a quoted BEGIN line (words of other widths, other characters, a
    blank line) stays as written."""
    total, lines = width, 1
    for start, end, _ in _cut_pem_lines(text, after, until):
        run = _cut_pem_run(text, start, end, framed)
        if not run or run[1] - run[0] > width:
            break
        total += run[1] - run[0]
        if run[1] - run[0] < width:
            break  # the last, shorter line
        lines += 1
    return total if lines >= 2 else 0


def _strip_pgp_crc(parts: List[str], pem_kind: str) -> List[str]:
    if "PGP" in pem_kind and len(parts) >= 2 and len(parts[-1]) == 5 and parts[-1][0] == "=" and "=" not in parts[-1][1:]:
        return parts[:-1]
    return parts


def _decode_pem_lines(lines: List[str]) -> bool:
    joined = "".join(lines)
    if len(joined) % 4 != 0 or len(joined) < 32:
        return False
    try:
        return len(base64.b64decode(joined, validate=True)) >= 24
    except Exception:
        return False


def _is_valid_pem_body(pem_kind: str, pem_body: str, *, begin_quoted: bool = False, spaced: bool = False) -> bool:
    """Validate strict RFC 4648 base64 payload (>= 24 decoded bytes) with uniform blockquote/diff prefixes."""
    if spaced:
        parts = _strip_pgp_crc(pem_body.split(), pem_kind)
        return bool(parts) and _decode_pem_lines(parts)
    lines = [ln.strip(" \t") for ln in _PEM_LINE_SPLIT_RE.split(pem_body) if ln.strip(" \t")]
    if not lines:
        return False
    if begin_quoted and all(ln.startswith(">") for ln in lines):
        lines = [ln.lstrip("> \t") for ln in lines]
        lines = [ln for ln in lines if ln]
        if not lines:
            return False
    if any(ln.startswith(">") for ln in lines):
        return False
    plain = _strip_pgp_crc(lines, pem_kind)
    if plain and _decode_pem_lines(plain):
        return True
    # Unified-diff / patch '+'- or '-'-prefixed key bodies (uniform prefix on every line).
    for prefix in ("+", "-"):
        if all(ln.startswith(prefix) for ln in lines):
            stripped = _strip_pgp_crc([ln[1:] for ln in lines if len(ln) > 1], pem_kind)
            if stripped and _decode_pem_lines(stripped):
                return True
    return False


def redact_pem_private_keys_ex(
    text: str, *, walk: Optional[MaskWalk] = None, unterminated: bool = False,
) -> Tuple[str, bool]:
    """Redact PEM/OpenSSH/PGP private-key bodies in O(N) time and report whether any block matched.

    ``unterminated`` (one process stream as written, never a copy that joins streams) also masks the body lines of a key
    whose block never closed (``_cut_private_keys``); blank and other lines stay readable."""
    if "-----BEGIN " not in text:
        return text, False
    matched = False

    def _sub(match: re.Match[str]) -> str:
        nonlocal matched
        if not _is_valid_pem_body(
            match.group("pem_kind"), match.group("pem_body"), begin_quoted=">" in match.group("pem_q"),
        ):
            return match.group(0)
        matched = True
        nl = match.group("pem_nl")
        return f"{match.group('pem_begin')}{nl}{match.group('pem_hdr')}[REDACTED_PRIVATE_KEY]{nl}{match.group('pem_end')}"

    def _sub_spaced(match: re.Match[str]) -> str:
        nonlocal matched
        if not _is_valid_pem_body(match.group("pem_kind"), match.group("pem_body"), spaced=True):
            return match.group(0)
        matched = True
        return f"{match.group('pem_begin')} [REDACTED_PRIVATE_KEY] {match.group('pem_end')}"

    replace = walk.substitute if walk is not None else (lambda pattern, repl, value: pattern.sub(repl, value))
    out = replace(_RAW_PEM_PRIVATE_KEY_RE, _sub, text)
    if r"\n" in out or r"\r" in out:
        out = replace(_ESC_PEM_PRIVATE_KEY_RE, _sub, out)
    if "-----BEGIN " in out:
        out = replace(_SPACED_PEM_PRIVATE_KEY_RE, _sub_spaced, out)
    if unterminated and (edits := _cut_private_keys(out)):
        matched = True
        if walk is not None:
            out = walk.splice(edits, out)
        else:
            parts, position = [], 0
            for start, end, mask in edits:
                parts.extend((out[position:start], mask))
                position = end
            out = "".join(parts + [out[position:]])
    return out, matched


def redact_pem_private_keys(text: str, *, walk: Optional[MaskWalk] = None, unterminated: bool = False) -> str:
    """Redact verified PEM/OpenSSH/PGP private-key bodies in O(N) time while preserving framing and headers."""
    return redact_pem_private_keys_ex(text, walk=walk, unterminated=unterminated)[0]


def strip_masked_secrets(settings: Dict[str, Any], *, known_setting_keys: Collection[str]) -> Dict[str, Any]:
    """Blank recognized top-level placeholders before read or persistence.

    Read-side repair for an install an older round-trip already poisoned: the
    placeholder is dropped on load, the Settings field reads as empty, and the
    owner re-enters the real key instead of an endpoint seeing ``Bearer ***``.
    Silent by design — ``load_settings`` runs on nearly every request, so a
    warning here would be per-request noise; the emptied field is the
    owner-facing signal.

    Mutates and returns ``settings`` so a caller can wrap an existing return.
    """
    for key, value in settings.items():
        if key in MASKED_SECRET_SETTING_KEYS:
            masked = looks_masked_settings_secret(key, value)
        elif is_custom_secret_setting_key(key, known_setting_keys=known_setting_keys):
            masked = looks_masked_settings_secret(key, value)
        else:
            masked = False
        if masked:
            settings[key] = ""
    return settings
