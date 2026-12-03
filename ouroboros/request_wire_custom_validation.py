"""Parser-issued validation receipts for exact OpenAI Chat custom calls.

A schema resolves in-document and bundled refs only, without I/O; an unresolved ref is ``invalid_schema``.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Mapping

from ouroboros.request_wire_contract import _valid_sha256, canonical_sha256
from ouroboros.utils import truncate_within_limit

if TYPE_CHECKING:
    from ouroboros.request_wire_receipts import WireCandidateManifest


CUSTOM_ARGUMENT_ERROR_CODES = frozenset({
    "arguments_not_object",
    "invalid_json",
    "invalid_schema",
    "schema_validation_failed",
    "unknown_tool",
})
_CUSTOM_ARGUMENT_BINDING_TOKEN = object()
_VIOLATIONS_SHOWN = 3
_VIOLATION_CHARS = 200


@dataclass(frozen=True)
class CustomArgumentValidationReceipt:
    """Outcome derived by the parser from one candidate-owned schema binding.

    ``detail`` explains a failed schema validation for the refusal the model reads: which
    constraint failed and where. It is an explanation, not identity: no digest or equality uses it.
    """

    candidate_sha256: str
    catalog_sha256: str
    tool_call_id: str
    tool_name: str
    schema_sha256: str
    arguments_sha256: str
    decoded_object: bool
    valid: bool
    error_code: str = ""
    detail: str = field(default="", compare=False)
    schema_read: tuple[str, str | None] | None = field(default=None, compare=False, repr=False)
    _binding_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._binding_token is not _CUSTOM_ARGUMENT_BINDING_TOKEN:
            raise ValueError("custom validation receipt must be parser-issued")
        for digest in (
            self.candidate_sha256,
            self.catalog_sha256,
            self.schema_sha256,
            self.arguments_sha256,
        ):
            if not _valid_sha256(digest):
                raise ValueError("malformed custom validation digest")
        if not self.tool_call_id or not self.tool_name:
            raise ValueError("custom validation requires tool-call identity")
        if self.valid and (not self.decoded_object or self.error_code):
            raise ValueError("valid custom arguments cannot carry an error")
        if not self.valid and self.error_code not in CUSTOM_ARGUMENT_ERROR_CODES:
            raise ValueError("invalid custom arguments require a typed error")
        if not isinstance(self.detail, str) or (self.valid and self.detail):
            raise ValueError("only a refused custom call carries an explanation")
        object.__setattr__(self, "_binding_token", None)

    @property
    def allows_execution(self) -> bool:
        return self.valid

    @property
    def proves_wire_acceptance(self) -> bool:
        return self.decoded_object and self.error_code not in {
            "arguments_not_object",
            "invalid_json",
            "unknown_tool",
        }

    def as_dict(self) -> Dict[str, Any]:
        return {
            "candidate_sha256": self.candidate_sha256,
            "catalog_sha256": self.catalog_sha256,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "schema_sha256": self.schema_sha256,
            "arguments_sha256": self.arguments_sha256,
            "decoded_object": self.decoded_object,
            "valid": self.valid,
            "error_code": self.error_code,
        }


def _reject_non_json_constant(value: str) -> Any:
    raise ValueError(f"non-JSON numeric constant: {value}")


def _violation(error: Any) -> str:
    """One failed constraint as jsonschema words it, after its field path, bounded."""
    where = "/".join(str(part) for part in error.absolute_path)
    text = f"{where}: {error.message}" if where else str(error.message)
    return truncate_within_limit(text, _VIOLATION_CHARS)


def _schema_validation_error(
    schema: Mapping[str, Any],
    arguments: Mapping[str, Any],
    tool_name: str,
) -> tuple[str, str]:
    """Contain all jsonschema construction/resolution failures at its boundary.

    Returns the error code and, for a failed validation, which constraints failed where: a
    refusal that names no field is retried unchanged (DEVELOPMENT "LLM-first affordances").
    The first error decides the code exactly as before; later ones only add to the explanation.
    """
    from jsonschema import validators
    from referencing import Registry

    try:
        validator_class = validators.validator_for(schema)
        validator_class.check_schema(schema)
        # Resolve in-document/bundled resources, never fetch server-supplied refs.
        validator = validator_class(schema, registry=Registry())
        errors = iter(validator.iter_errors(arguments))
        error = next(errors, None)
    except Exception:
        # jsonschema has no public common base for schema, regex, and reference
        # failures. Keep the broad catch around third-party schema work only.
        return "invalid_schema", ""
    if error is None:
        return "", ""
    found = [error]
    try:
        # Read one extra error so a bounded explanation discloses that more failures exist.
        found.extend(itertools.islice(errors, _VIOLATIONS_SHOWN))
    except Exception:
        pass  # a later schema failure only shortens the explanation; the first error decided the code
    detail = "; ".join(_violation(item) for item in found[:_VIOLATIONS_SHOWN])
    if len(found) > _VIOLATIONS_SHOWN:
        detail += "; further violations not shown"
    for item in found[:_VIOLATIONS_SHOWN]:
        if hint := _canonical_spelling(tool_name, arguments, validator, item):
            detail += f"; Canonical syntax: {hint}"
            break
    return "schema_validation_failed", detail


def _canonical_spelling(tool_name: str, arguments: Mapping[str, Any], validator: Any, error: Any) -> str:
    """Illustrate a reported violation only, using the same candidate binding that rejected it."""
    schema = validator.schema
    path = tuple(error.absolute_path)
    if (tool_name == "edit_batch" and "path" in arguments and "path" not in schema.get("properties", {})
            and error.validator == "required" and len(path) == 2 and path[0] == "edits"
            and isinstance(path[1], int) and "path" in error.validator_value
            and isinstance(error.instance, dict) and "path" not in error.instance):
        hint = "put `path` inside each edit, keep explicit paths, and omit the top-level `path`"
        example = {"edits": [{"path": "example.txt", "old_str": "before", "new_str": "after"}]}
        try:
            if validator.is_valid(example):
                return hint + "; for example, " + json.dumps(example, separators=(",", ":"))
        except Exception:
            pass  # optional example only; an unresolvable branch must not mask the original refusal
        return hint
    if (tool_name == "schedule_subagent" and not path and error.validator == "additionalProperties"
            and error.validator_value is False and "title" in arguments and "title" not in error.schema.get("properties", {})
            and not error.schema.get("patternProperties") and "objective" in schema.get("properties", {})):
        required = ", ".join(f"`{name}`" for name in schema.get("required", ()))
        return "remove `title`. `objective` names the work" + (f"; required here: {required}" if required else "")
    return ""


def issue_custom_argument_validation_receipt(
    *,
    candidate: "WireCandidateManifest",
    tool_call_id: str,
    tool_name: str,
    raw_input: str,
) -> CustomArgumentValidationReceipt:
    """Validate one raw call against its exact candidate-owned catalog binding."""
    from ouroboros.request_wire_receipts import WireCandidateManifest

    if not isinstance(candidate, WireCandidateManifest):
        raise ValueError("custom validation requires a factory-issued wire candidate")
    profile = candidate.accepted_profile
    catalog = candidate.custom_catalog
    if (
        profile.provider != "openai"
        or profile.api_surface != "chat.completions"
        or profile.tool_dialect != "openai_chat_custom"
        or catalog is None
    ):
        raise ValueError("custom validation requires an OpenAI Chat custom candidate")
    if (
        not isinstance(tool_call_id, str)
        or not tool_call_id
        or tool_call_id != tool_call_id.strip()
        or not isinstance(tool_name, str)
        or not tool_name
        or tool_name != tool_name.strip()
        or not isinstance(raw_input, str)
    ):
        raise ValueError("custom validation requires one exact raw call")

    binding = catalog.schema_binding(tool_name)
    schema_sha256 = binding.schema_sha256 if binding is not None else canonical_sha256(None)
    arguments_sha256 = canonical_sha256(raw_input)
    decoded_object = False
    valid = False
    error_code = detail = ""
    schema_read = None
    try:
        arguments = json.loads(raw_input, parse_constant=_reject_non_json_constant)
    except (TypeError, ValueError, json.JSONDecodeError):
        error_code = "invalid_json"
    else:
        decoded_object = isinstance(arguments, dict)
        if not decoded_object:
            error_code = "arguments_not_object"
        elif binding is None:
            error_code = "unknown_tool"
        else:
            error_code, detail = _schema_validation_error(binding.schema(), arguments, tool_name)
            valid = not error_code
    if valid and tool_name == "enable_tools" and arguments.get("schema_only") is True:
        name = arguments.get("tools")
        if isinstance(name, str) and (name := name.strip()) and "," not in name:
            selected = catalog.schema_binding(name)
            if candidate.tool_choice_names and name not in candidate.tool_choice_names:
                schema_read = (name, None)
            elif selected is not None:
                schema_read = (name, selected.schema_json)
            # A general (not allowed_tools-scoped) discovery read outside this physical
            # catalog still resolves as ordinary discovery. No snapshot grants access.
    return CustomArgumentValidationReceipt(
        candidate_sha256=candidate.candidate_sha256,
        catalog_sha256=catalog.catalog_sha256,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        schema_sha256=schema_sha256,
        arguments_sha256=arguments_sha256,
        decoded_object=decoded_object,
        valid=valid,
        error_code=error_code,
        detail=detail,
        schema_read=schema_read,
        _binding_token=_CUSTOM_ARGUMENT_BINDING_TOKEN,
    )
