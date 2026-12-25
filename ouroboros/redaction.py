"""Secret redaction of stored projections: the rules, the walk and the record of what it masked.

Every durable diagnostic copy of a payload (the private ledger's call records, review and tool
projections, log lines) masks secret VALUES while structure, paths and all other text stay
(BIBLE P1). ``redact_projection`` walks a value and returns the masked copy with one
``RedactionRecord`` per rule that fired; the ledger lists them in its manifest and the model-send
seal discloses them as exclusions (docs/MODEL_SEND_OBSERVABILITY.md §4). The token shapes and the
JSON Schema words are shared with ``secret_masking``; the key-name rules live here.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote, quote_plus, unquote

from ouroboros.secret_masking import (
    SCHEMA_KINDS, SCHEMA_MAPS, SCHEMA_NOTES, SECRET_TOKEN_PATTERNS, call_mask_walk, configured_secret_values,
    UNVERIFIED_SETTING_REFERENCE as UNVERIFIED_SETTING_REFERENCE, known_value_echoes, masked_form_value,
    masked_setting_references, opaque_argument, opaque_field_names, redact_known_values, redact_pem_private_keys,
    unique_shown_key,
)
from ouroboros.tool_capabilities import GATEWAY_TOOL_NAMES
from ouroboros.utils import sanitize_tool_result_for_log

# A trailing quantity/identity qualifier names METADATA about a credential —
# a count, budget, or label — never the secret value itself (``token_estimate``,
# ``token_budget``, ``credential_profile_id``). Structural rule replacing the
# per-name ``_NON_SECRET_KEY_NAMES`` allowlist (#447 G11: each new metadata
# field used to need one more allowlist patch or be destroyed irreversibly).
# Trailing-only on purpose: ``id_token`` (OIDC) stays a secret.
_METADATA_QUALIFIER_SEGMENTS = frozenset({
    "count", "counts", "estimate", "estimates", "total", "totals",
    "budget", "budgets", "limit", "limits", "usage", "details",
    "id", "ids", "index", "type", "kind", "len", "length", "size",
    "num", "number",
})
_SECRET_KEY_EXACT = frozenset({
    "authorization",
    "auth_token",
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "password",
    "passwd",
    "passphrase",
    "token",
    "secret",
    "apikey",
    "credential",
    "credentials",
    "private_key",
    "private_key_pem",
    "stripe_secret_key",
    "secret_key",
    "client_secret",
    "api_key",
})
_SECRET_KEY_SUFFIXES = (
    "_api_key",
    "_token",
    "_secret",
    "_password",
    "_passwd",
    "_passphrase",
    "_authorization",
    "_access_token",
    "_refresh_token",
    "_credential",
    "_credentials",
    "_private_key",
    "_private_key_pem",
    "_secret_key",
    "_secret_access_key",
    "_client_secret",
)
# Some credential labels are emitted without separators (for example
# ``authtoken`` or ``vendorapikey``).  Keep this list deliberately narrower
# than a generic ``key`` suffix: ordinary forensic fields such as ``monkey``,
# ``hockey``, and ``keynote`` must remain reconstructible.
_SECRET_KEY_COMPOUND_SUFFIXES = (
    "token",
    "secret",
    "password",
    "passwd",
    "passphrase",
    "apikey",
    "credential",
    "credentials",
    "authorization",
    "privatekey",
    "secretkey",
    "accesskey",
    "clientsecret",
)
# Whole-segment credential markers may carry a trailing version or environment
# qualifier.  Match contiguous normalized segments, never raw substrings, so
# names such as ``monkey``, ``hockey``, and ``keynote`` remain non-secret.
_SECRET_KEY_SEGMENT_MARKERS: Tuple[Tuple[str, ...], ...] = (
    ("api", "key"),
    ("client", "secret"),
)
# Diagnostic token formats live in ``secret_masking``; file-tool reads do not
# alter source bytes. This module keeps its historical private name.
_TOKEN_PATTERNS = SECRET_TOKEN_PATTERNS
_SECRET_QUERY_PARAM_RE = re.compile(
    r"(?i)(?P<prefix>[?&])(?P<key>[A-Za-z_][A-Za-z0-9_.-]*)"
    r"(?P<separator>=)(?P<value>[^&#\s]+)"
)
_SECRET_LITERAL_RE = re.compile(
    r"""(?im)(?P<prefix>(?:^|[\s,{])["']?[A-Za-z_][A-Za-z0-9_-]*["']?\s*[:=]\s*["']?)(?P<value>[^"'\s,}]{12,})(?P<suffix>["']?)"""
)
_SECRET_LITERAL_KEY_RE = re.compile(r"""["']?(?P<key>[A-Za-z_][A-Za-z0-9_-]*)["']?\s*[:=]\s*["']?$""")
# Generic credential-dump catch: a ``name: <opaque-token>`` / ``name = <token>`` line
# whose VALUE looks credential-like (>=32 chars, opaque charset, contains BOTH a
# letter and a digit) even when the NAME carries no secret keyword. This catches
# provider-named key dumps (e.g. ``openrouter: <token>``, ``cloud_ru: <token>``) that
# the keyword-keyed literal rule above misses. Every hit is recorded in the manifest,
# so any over-redaction is auditable rather than silent.
_SECRET_GENERIC_KV_RE = re.compile(
    r"""(?im)(?P<prefix>(?:^|[\s,{])["']?[A-Za-z_][A-Za-z0-9_-]*["']?\s*[:=]\s*["']?)"""
    r"""(?P<value>(?=[A-Za-z0-9_\-.+/=]*[A-Za-z])(?=[A-Za-z0-9_\-.+/=]*[0-9])[A-Za-z0-9_\-.+/=]{32,})"""
    r"""(?P<suffix>["']?)(?=[\s,}]|$)"""
)
# The generic name:value dump catch fires ONLY when the KEY itself signals a
# credential — a provider name or a generic secret word. This is an ALLOWLIST, not a
# denylist: it cannot eat opaque-but-cognitive values (commit SHAs, content hashes,
# UUIDs, route fingerprints, model ids, base64/answer text) under structural keys,
# preserving P1 reconstructibility. The literal keyword rule + dedicated token patterns
# already cover keyword-keyed and well-known-shape secrets; this only ADDS provider-named
# dumps (e.g. ``openrouter: <token>``) that carry no secret keyword. Every hit is logged
# in the redaction manifest, so masking stays auditable rather than silent.
_GENERIC_KV_SECRET_KEY_HINTS = (
    "key", "token", "secret", "auth", "bearer", "cred", "password", "passwd",
    "passphrase", "apikey", "access_token", "openrouter", "openai", "anthropic",
    "cloudru", "cloud_ru", "gigachat", "groq", "deepseek", "together", "fireworks",
    "mistral", "cohere", "perplexity", "replicate", "huggingface", "azure", "xai", "zai", "aimlapi",
)


def _generic_kv_key_is_secretish(key_norm: str) -> bool:
    return bool(key_norm) and any(hint in key_norm for hint in _GENERIC_KV_SECRET_KEY_HINTS)


def _normalize_key_name(name: str) -> str:
    text = str(name or "").strip()
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", text)
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _is_secret_key_name(name: str) -> bool:
    normalized = _normalize_key_name(name)
    if not normalized:
        return False
    ordered_parts = tuple(normalized.split("_"))
    if ordered_parts[-1] in _METADATA_QUALIFIER_SEGMENTS:
        # Metadata ABOUT a credential, not the credential (the value-shape rules
        # in _redact_text still catch a real secret parked under such a key).
        return False
    if normalized in _SECRET_KEY_EXACT or normalized.endswith(_SECRET_KEY_SUFFIXES):
        return True
    if normalized.endswith(_SECRET_KEY_COMPOUND_SUFFIXES):
        return True
    if any(
        ordered_parts[start : start + len(marker)] == marker
        for marker in _SECRET_KEY_SEGMENT_MARKERS
        for start in range(len(ordered_parts) - len(marker) + 1)
    ):
        return True
    parts = set(ordered_parts)
    if "token" in parts or "password" in parts or "passwd" in parts or "passphrase" in parts:
        return True
    if "secret" in parts and parts & {"key", "token", "access", "credential", "credentials"}:
        return True
    if "private" in parts and "key" in parts:
        return True
    if "credential" in parts or "credentials" in parts:
        return True
    return False


@dataclass
class RedactionRecord:
    """One redaction fact for a projection, never the original secret."""

    path: str
    rule: str


@dataclass
class RedactionResult:
    """Redacted value plus a manifest of the redaction rules that fired."""

    value: Any
    records: List[RedactionRecord] = field(default_factory=list)

    def manifest(self) -> Dict[str, Any]:
        return {
            "redacted": bool(self.records),
            "count": len(self.records),
            "rules": [
                {"path": item.path, "rule": item.rule}
                for item in self.records
            ],
        }


def _rule_sub(pattern, repl, text: str, walk) -> str:
    """One rule application: this module's own ``pattern.sub``, or the walk's span-keeping substitute."""
    return pattern.sub(repl, text) if walk is None else walk.substitute(pattern, repl, text)


def _redact_text(text: str, records: List[RedactionRecord], path: str, *, walk=None) -> str:
    """``text`` with every rule applied in this order. ``walk`` (an internal ``secret_masking.MaskWalk``) runs the
    same rules with the selected Settings values' occurrences kept in view; None is the established single walk."""
    out = text
    for rule, pattern in _TOKEN_PATTERNS:
        if rule == "url_credentials":
            def _url_repl(match: re.Match[str]) -> str:
                records.append(RedactionRecord(path=path, rule=rule))
                return f"{match.group(1)}***REDACTED***:***REDACTED***@"

            out = _rule_sub(pattern, _url_repl, out, walk)
            continue
        def _repl(match: re.Match[str], _rule: str = rule) -> str:
            records.append(RedactionRecord(path=path, rule=_rule))
            return "***REDACTED***"

        out = _rule_sub(pattern, _repl, out, walk)

    def _query_param_repl(match: re.Match[str]) -> str:
        if not _is_secret_key_name(match.group("key")):
            return match.group(0)
        records.append(RedactionRecord(path=path, rule="secret_query_parameter"))
        return (
            f"{match.group('prefix')}{match.group('key')}"
            f"{match.group('separator')}***REDACTED***"
        )

    out = _rule_sub(_SECRET_QUERY_PARAM_RE, _query_param_repl, out, walk)

    def _literal_repl(match: re.Match[str]) -> str:
        prefix = match.group("prefix")
        key_match = _SECRET_LITERAL_KEY_RE.search(prefix)
        if key_match and not _is_secret_key_name(key_match.group("key")):
            return match.group(0)
        records.append(RedactionRecord(path=path, rule="secret_literal_assignment"))
        return f"{prefix}***REDACTED***{match.group('suffix')}"

    out = _rule_sub(_SECRET_LITERAL_RE, _literal_repl, out, walk)

    def _generic_kv_repl(match: re.Match[str]) -> str:
        # Mask ONLY when the key itself signals a credential (provider name / secret
        # word); a structural or cognitive key (sha/commit/uuid/model/answer/...) is
        # left intact so the authoritative blob never loses forensic/answer data (P1).
        _km = _SECRET_LITERAL_KEY_RE.search(match.group("prefix"))
        _kn = _normalize_key_name(_km.group("key")) if _km else ""
        if not _generic_kv_key_is_secretish(_kn):
            return match.group(0)
        records.append(RedactionRecord(path=path, rule="secret_generic_kv"))
        return f"{match.group('prefix')}***REDACTED***{match.group('suffix')}"

    out = _rule_sub(_SECRET_GENERIC_KV_RE, _generic_kv_repl, out, walk)
    return out


def _secret_value_fingerprint(value: Any) -> str:
    """Non-secret meta of a redacted value: type, length, sha256 first 8 hex.

    The default authoritative blob is the redacted one, so bare destruction is
    irreversible (#447 G11): the fingerprint keeps equality/rotation auditable
    (same secret → same digest) without persisting a single raw byte.
    """
    raw = value if isinstance(value, str) else json.dumps(
        value, ensure_ascii=False, sort_keys=True, default=str
    )
    digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"***REDACTED[{type(value).__name__}:len={len(raw)}:sha256_8={digest}]***"


def _schema_names(item: Any) -> bool:
    """A name map: every entry is a subschema - a boolean, ``{}``, or a dict saying what it accepts."""
    return isinstance(item, dict) and all(isinstance(sub, bool) or isinstance(sub, dict) and (
        not sub or (SCHEMA_KINDS | SCHEMA_MAPS) & set(sub)) for sub in item.values())


def _redact_any(value: Any, records: List[RedactionRecord], path: str, *, secret_literals: bool = False,
                schema: bool = False, part: Optional[Callable[..., Any]] = None, walk=None,
                text: Callable[..., str] = _redact_text, shown: Optional[Callable[[str], str]] = None,
                opaque: Optional[Callable[[str, Any, str], Any]] = None) -> Any:
    """The masked copy of ``value`` at ``path``, its records appended in walk order; ``part``, when given, redacts
    each dict element of a list reached from the root through dicts only (a request view's part, ``shared_values``).
    ``walk`` applies to the root string alone: it holds the occurrences of one text. ``text`` masks every string leaf.
    ``shown`` renders a key as a copy shows it (it and the record paths carry that form, two keys shown alike stay two);
    each value is still classified by its ORIGINAL key. ``opaque(key, item, path)`` answers a root field's own mask, or
    ``_NOT_OPAQUE`` (``opaque_argument``: what the call's tool makes opaque)."""
    if secret_literals and not isinstance(value, (dict, list, tuple, bool)) and value not in (None, ""):
        records.append(RedactionRecord(path=path, rule="secret_key_name"))
        return _secret_value_fingerprint(value)
    if isinstance(value, dict):
        # A JSON Schema's name maps name parameters (``page_token``), not credentials: names and shapes
        # stay readable (P1: tool schemas); under a credential-named one every value but its notes is masked.
        kinds = value.get("type") if isinstance(value.get("type"), list) else [value.get("type")]
        schema = schema or "object" in [str(kind).lower() for kind in kinds]
        out: Dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            name = key_text if shown is None else unique_shown_key(out, shown(key_text))
            item_path = f"{path}.{name}" if path else name
            if opaque is not None and (masked := opaque(key_text, item, item_path)) is not _NOT_OPAQUE:
                out[name] = masked
            elif schema and key_text in SCHEMA_MAPS and _schema_names(item):
                names: Dict[str, Any] = {}
                for sub_key, sub in item.items():
                    sub_name = str(sub_key) if shown is None else unique_shown_key(names, shown(str(sub_key)))
                    names[sub_name] = _redact_any(sub, records, f"{item_path}.{sub_name}", schema=True, part=part,
                                                  text=text, shown=shown,
                                                  secret_literals=secret_literals or _is_secret_key_name(str(sub_key)))
                out[name] = names
            elif key_text == "secret_files_from_settings":
                records.append(RedactionRecord(path=item_path, rule="settings_file_references"))
                out[name] = "[SETTINGS_FILE_REFERENCES]"
            elif _is_secret_key_name(key_text):
                if item not in (None, "", False):
                    records.append(RedactionRecord(path=item_path, rule="secret_key_name"))
                out[name] = (
                    _secret_value_fingerprint(item) if item not in (None, "", False) else item
                )
            else:
                out[name] = _redact_any(item, records, item_path, part=part, text=text, shown=shown,
                                        secret_literals=secret_literals and key_text not in SCHEMA_NOTES)
        return out
    if isinstance(value, (list, tuple)):
        return [part(item, records, f"{path}[{idx}]", secret_literals) if part is not None and isinstance(item, dict)
                else _redact_any(item, records, f"{path}[{idx}]", secret_literals=secret_literals, text=text, shown=shown)
                for idx, item in enumerate(value)]
    if isinstance(value, str):
        return text(value, records, path, walk=walk)
    return value


def part_fact(item: Any, facts: Dict[tuple, tuple], *, path: str = "$",
              secret_literals: bool = False) -> Optional[Tuple[Any, Tuple[Tuple[str, str], ...]]]:
    """``(masked value, records)`` of one request-view part, worked out once per its bytes and its parent's flags
    (``secret_literals``; a list element never inherits ``schema``), then reused from ``facts``. The bytes keep the
    part's key order, which is the walk's and so its records' order (the CAS address is the sorted form).
    The value is None when custody projection and redaction leave the part's bytes alone (it is public as it is);
    record paths are relative to the part. None for a part that is not plain JSON: bytes made with ``default=str``
    would not name its value, so it is walked each time. Working a fact out counts its bytes as ``secret_scan``."""
    keyed = _keyed_part_fact(item, facts, path=path, secret_literals=secret_literals)
    return None if keyed is None else keyed[1]


def _keyed_part_fact(
    item: Any, facts: Dict[tuple, tuple], *, path: str = "$", secret_literals: bool = False,
) -> Optional[Tuple[tuple, tuple, int]]:
    """Return the exact ordered JSON + flags key, its checked fact and ordered byte count."""
    try:
        raw = json.dumps(item, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError):
        return None
    key = (hashlib.sha256(raw).hexdigest(), secret_literals)
    fact = facts.get(key)
    if fact is None:
        from ouroboros.anthropic_native_custody import observability_custody_projection
        from ouroboros.context_timing import counted

        projected, found = observability_custody_projection(item), []
        value = _redact_any(projected, found, path, secret_literals=secret_literals)
        public = not found and json.dumps(projected, ensure_ascii=False).encode("utf-8") == raw
        fact = facts[key] = (None if public else value, tuple((record.path[len(path):], record.rule) for record in found))
        counted("secret_scan", len(raw), key=key)
    return key, fact, len(raw)


def redact_projection(value: Any, *, facts: Optional[Dict[tuple, tuple]] = None, walk=None) -> RedactionResult:
    """``value`` with its secret values masked and one record per rule that fired. With ``facts``, ``value`` is a
    request view: each part (``shared_values``) is redacted once per ``part_fact`` key and its records re-rooted where
    it stands, so the result is byte for byte the whole walk's. ``walk``: see ``_redact_text``."""
    def part(item: Any, records: List[RedactionRecord], path: str, secret_literals: bool) -> Any:
        found = part_fact(item, facts, path=path, secret_literals=secret_literals)
        if found is None:
            return _redact_any(item, records, path, secret_literals=secret_literals)
        records.extend(RedactionRecord(path=path + suffix, rule=rule) for suffix, rule in found[1])
        return item if found[0] is None else found[0]

    records: List[RedactionRecord] = []
    return RedactionResult(_redact_any(value, records, "$", part=part if facts is not None else None, walk=walk), records)


_LOG_KEYS: Tuple[Tuple[str, ...], frozenset] = ((), frozenset())  # what ``saved_key_values`` last read, and its spellings


def saved_key_values() -> Tuple[str, ...]:
    """``configured_secret_values``; an answer is kept for the logs of this process (``mask_for_log``)."""
    global _LOG_KEYS
    values = configured_secret_values()
    if values and values != _LOG_KEYS[0]:  # nothing read or none saved: what a log hid before stays hidden
        in_address = {spell(value, errors="replace") for value in values for spell in (quote, quote_plus)}
        _LOG_KEYS = values, frozenset(known_value_echoes({*values, *in_address}))
    return values


def projected_text(text: str, *, walk=None) -> str:
    """``redact_projection`` of one text."""
    return redact_projection(text, walk=walk).value


def mask_for_log(text: str, rules: Callable[..., str] = sanitize_tool_result_for_log) -> str:
    """``rules`` over a log's copy of ``text``, with the keys saved in Settings masked too: the rules know few keys by
    their form. Both read the original text, as for a call's arguments, so neither hides from the other what it looks for.
    The keys are those this process last read; nothing is read here, for a line can be logged inside a save, under its lock."""
    kept = [key for key in _LOG_KEYS[1] if key in text]
    if not kept:
        return rules(text)
    try:
        walk = call_mask_walk(text, kept)
        return walk.finish(rules(text, walk=walk))
    except Exception:  # a walk that does not complete costs no row: what the rules do alone, then the values
        return redact_known_values(rules(text), kept)


_NOT_OPAQUE = object()  # ``_redact_any``'s ``opaque``: this field has no mask of its tool's own


def _omitted_unparsed(tool: str, raw: Any) -> Optional[str]:
    """A marker in place of a call's argument text no parser bounded (``raw_arguments``) when this tool has opaque
    fields and the text may hold one (it names one, or escapes a name with ``\\u``), or the tool is a gateway (its
    text holds another tool's call, whatever field it names): without field boundaries no rule can find that value.
    Other unparsed text stays as ordinary arg-error evidence; the call and its history keep it."""
    if not isinstance(raw, str) or not raw:
        return None
    names = opaque_field_names(tool)
    if tool not in GATEWAY_TOOL_NAMES and (not names or not ("\\u" in raw or any(name in raw for name in names))):
        return None
    return f"[OMITTED: unparsed {tool} arguments, {len(raw)} chars]"


def _omitted_payload(tool: str, value: Any) -> str:
    """A gateway envelope's value no reading bounds, by kind and size only; never parsed nor serialized."""
    size = (f", {len(value)} chars" if isinstance(value, str)
            else f", {len(value)} items" if isinstance(value, (list, tuple, dict)) else "")
    return f"[OMITTED: {tool} payload, {type(value).__name__}{size}]"


def redact_call_projection(value: Any, *, tool: str = "") -> RedactionResult:
    """``redact_projection`` of a tool call's own arguments, for a copy someone reads or keeps (a log row, a notice, the
    retained dispatch source): private-key blocks and the configured Settings values are masked too, over one walk of
    each original text, so a conventional rule that cuts a value leaves no part of it. ``tool`` (the resolved tool's
    name) adds its own field rules (``opaque_argument``; a gateway envelope's ``arguments`` take its target's); without
    it only the call's words decide."""
    return _call_projection(value, saved_key_values(), tool=tool)


def _call_projection(value: Any, secrets: Tuple[str, ...], *, tool: str = "", path: str = "$") -> RedactionResult:
    records: List[RedactionRecord] = []
    echoes = known_value_echoes(secrets)  # once: most strings hold none of them

    def text(leaf: str, records: List[RedactionRecord], path: str, *, walk=None) -> str:
        walk = call_mask_walk(leaf, secrets if any(echo in leaf for echo in echoes) else ())
        if walk.spans:
            records.append(RedactionRecord(path=path, rule="configured_value"))
        keyless = redact_pem_private_keys(leaf, walk=walk)
        if keyless != leaf:
            records.append(RedactionRecord(path=path, rule="private_key_block"))
        return walk.finish(_redact_text(keyless, records, path, walk=walk))

    def shown(key: Any) -> str:  # a key's display; its value is still classified by the key itself
        return text(str(key), [], "")

    def opaque(key: str, item: Any, item_path: str) -> Any:
        if tool in GATEWAY_TOOL_NAMES and not (key == "name" and isinstance(item, str)):
            # An envelope dispatch did not unwrap (its door refused it, or its target or arguments are invalid): its
            # ``arguments`` object is the named target's own call, masked with that tool's field rules; any other value
            # (text, a list, a scalar, an object with no target named, a ``name`` that is no text, a key beside ``name``
            # and ``arguments``) is no field of the envelope a rule can bound, so the copy names its kind and size and
            # keeps the envelope's other facts.
            if item is None:
                return item
            target = value.get("name").strip() if isinstance(value.get("name"), str) else ""
            if key == "arguments" and isinstance(item, dict) and target:
                found = _call_projection(item, secrets, tool=target, path=item_path)
                records.extend(found.records)
                return found.value
            records.append(RedactionRecord(path=item_path, rule="unbounded_call_payload"))
            return _omitted_payload(tool, item)
        rule = opaque_argument(tool, value, key)
        if rule == "form_value":
            if item not in (None, "", 0, False):
                records.append(RedactionRecord(path=item_path, rule="form_value"))
            return masked_form_value(item)
        if rule == "setting_references":
            from ouroboros.config import SETTINGS_DEFAULTS  # product names only: this copy reads no Settings names

            masked, hidden = masked_setting_references(  # a named setting passes the same walk as any text
                item, SETTINGS_DEFAULTS, key=shown, name=lambda reference: text(reference, records, item_path))
            if hidden:
                records.append(RedactionRecord(path=item_path, rule="unverified_setting_reference"))
            return masked
        return _NOT_OPAQUE

    if tool in GATEWAY_TOOL_NAMES and value is not None and not isinstance(value, dict):
        records.append(RedactionRecord(path=path, rule="unbounded_call_payload"))  # an envelope that is no object
        return RedactionResult(_omitted_payload(tool, value), records)
    return RedactionResult(_redact_any(value, records, path, text=text, shown=shown,
                                       opaque=opaque if tool else None), records)


def shown_page_address(scheme: str, host: str, path: str) -> Tuple[str, str]:
    """A page's ``(origin, path)`` for a reader, each secret in either masked where it stands. A value no mask can place
    hides what it is in: both when it runs across them or stands in another case (a browser lower-cases a host), the
    path when it is percent-encoded there."""
    origin, plain = scheme + host, unquote(path)
    secrets = saved_key_values()  # all parts of this display use the same snapshot
    start, shown, read, whole = _call_projection((origin, path, plain, origin + plain), secrets).value
    folded = whole.lower()
    if whole != start + read or any(value.lower() in folded for value in secrets):
        return f"{scheme}***", "/***"
    return start, shown if unquote(shown) == read else "/***"


def redact_call_record(record: Dict[str, Any]) -> RedactionResult:
    """A tool-call ledger record: its arguments as ``redact_call_projection`` masks them, with its ``tool``'s field
    rules (``_omitted_unparsed`` for text no parser bounded); its identities, results and other facts stay under the
    ordinary rules, so a common word that is also a setting never rewrites them. The record's own field names stay as
    written: its readers find them."""
    out, records, secrets, tool = {}, [], None, str(record.get("tool") or "")
    for key, item in record.items():
        if key in ("args", "arguments", "raw_arguments"):
            # Unparsed: the arg-error record's own text, or the dispatch source's ``{"raw_arguments": text}``.
            wrapped = isinstance(item, dict) and list(item) == ["raw_arguments"]
            omitted = _omitted_unparsed(tool, item["raw_arguments"] if wrapped else item if key == "raw_arguments" else None)
            if omitted is not None:
                records.append(RedactionRecord(path=f"$.{key}.raw_arguments" if wrapped else f"$.{key}",
                                               rule="unparsed_opaque_arguments"))
                out[key] = {"raw_arguments": omitted} if wrapped else omitted
                continue
            secrets = saved_key_values() if secrets is None else secrets
            found = _call_projection(item, secrets, tool=tool, path=f"$.{key}")
            out[key] = found.value
        else:
            found = redact_projection({key: item})
            out.update(found.value)
        records.extend(found.records)
    return RedactionResult(out, records)
