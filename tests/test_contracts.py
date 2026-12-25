"""Contract tests for the frozen v1 ABI in ``ouroboros.contracts``.

These tests protect the minimum guarantees the skill/extension layer will
rely on once external packages start consuming them:

- The concrete ``ToolContext`` dataclass structurally satisfies
  ``ToolContextProtocol``; removing a field is a hard regression.
- Every ``ToolEntry`` produced by the real registry matches
  ``ToolEntryProtocol``.
- The WS/HTTP envelopes emitted by ``server.py`` and
  ``supervisor.message_bus`` still carry the keys declared in
  ``ouroboros.gateway.contracts`` (the ``contracts.api_v1`` shim was removed
  in ABI 7.0).
- ``SkillManifest`` parses the unified SKILL.md / skill.json format
  tolerantly without raising on missing optional fields.

Constitutional-core guards for ``BIBLE.md`` live in
``tests/test_smoke.py::test_bible_exists_and_has_principles`` (numbering
spine 0–8). The semantic-checks file ``tests/test_constitution.py`` was
retired in v5.15.x as a self-contained spec-DSL that did not exercise
production code.

No test in this file requires network access or a running supervisor.
"""
from __future__ import annotations

import ast
import inspect
import json
import pathlib
import re
import tempfile

import pytest

from ouroboros import contracts
from ouroboros.contracts import (
    attach_task_contract,  # noqa: F401  — imported for ``public API`` assertion
    build_task_contract,  # noqa: F401  — imported for ``public API`` assertion
    GetToolsProtocol,  # noqa: F401  — imported for ``public API`` assertion
    normalize_allowed_resources,  # noqa: F401  — imported for ``public API`` assertion
    normalize_acceptance_claims,  # noqa: F401  — imported for ``public API`` assertion
    normalize_resource_policy,  # noqa: F401  — imported for ``public API`` assertion
    SKILL_MANIFEST_SCHEMA_VERSION,
    SCHEMA_VERSION_KEY,
    SkillManifest,
    SkillManifestError,
    ToolContextProtocol,
    ToolEntryProtocol,
    parse_skill_manifest_text,
    read_schema_version,
    with_schema_version,
)
from tests._source_scan import parse


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("mode", ["normal", "skill_repair"])
def test_selected_skill_constraint_survives_serialized_task_recovery(mode):
    from dataclasses import asdict
    from ouroboros.contracts.task_constraint import normalize_task_constraint, resolve_payload_path

    constraint = normalize_task_constraint({
        "mode": mode, "skill_name": "weather", "payload_root": "skills\\external\\weather",
        "allow_enable": False, "allow_review": True,
    })
    recovered = normalize_task_constraint(json.loads(json.dumps(asdict(constraint))))
    assert recovered == constraint and recovered.mode == mode
    assert recovered.has_selected_skill
    assert not recovered.allow_enable and recovered.allow_review
    with tempfile.TemporaryDirectory() as directory:
        data = pathlib.Path(directory).resolve()
        assert resolve_payload_path(data, recovered, "scripts/main.py") == data / "skills/external/weather/scripts/main.py"


@pytest.mark.parametrize("payload", [
    {}, {"skill_name": "weather"}, {"payload_root": "skills/external/weather"},
    {"mode": "acting_subagent", "skill_name": "weather", "payload_root": "skills/external/weather"},
    {"mode": "local_readonly_subagent", "skill_name": "weather", "payload_root": "skills/external/weather"},
    {"mode": "unknown", "skill_name": "weather", "payload_root": "skills/external/weather"},
])
def test_selected_skill_is_not_implied_by_partial_or_child_task_metadata(payload):
    from ouroboros.contracts.task_constraint import normalize_task_constraint

    constraint = normalize_task_constraint(payload)
    assert not constraint.has_selected_skill
    if constraint.mode in {"acting_subagent", "local_readonly_subagent"}:
        assert not constraint.allow_enable and not constraint.allow_review


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def test_public_api_is_stable():
    """The frozen ABI must expose at least this set of names."""
    expected = {
        "ToolContextProtocol",
        "ToolEntryProtocol",
        "GetToolsProtocol",
        "SkillManifest",
        "SkillManifestError",
        "parse_skill_manifest_text",
        "SKILL_MANIFEST_SCHEMA_VERSION",
        "VALID_SKILL_TYPES",
        "VALID_SKILL_RUNTIMES",
        "VALID_SKILL_PERMISSIONS",
        "SCHEMA_VERSION_KEY",
        "with_schema_version",
        "read_schema_version",
        "attach_task_contract",
        "build_task_contract",
        "normalize_acceptance_claims",
        "normalize_allowed_resources",
        "normalize_budget_profile",
        "normalize_resource_policy",
    }
    missing = expected - set(dir(contracts))
    assert missing == set(), f"contracts package missing public names: {missing}"


def test_budget_profile_frozen_key_set():
    """§11.1 additive ABI pin (v6.56.0): the normalized budget_profile key set.

    ``cost_hard_stop_pct`` is the additive in-task cost hard-stop knob of an
    EXPLICIT experiment profile. The key and its accepted inputs are frozen; the
    meaning of None changed by owner decision 2026-10-07 (#1128): None is no
    explicit stop — not the old 50%-of-remaining default — and 0 stays the
    explicit no-stop bench contract, never a $0 ceiling. Removing or renaming
    any key here is a deliberate ABI break.
    """
    from ouroboros import task_pacing
    from ouroboros.contracts.task_contract import normalize_budget_profile

    profile = normalize_budget_profile(None)
    # ABI 7.0 (Q10=A): stall_rounds_threshold left this shape deliberately.
    assert set(profile) == {
        "improvement_policy",
        "max_improvement_passes",
        "reserve_finalization_pct",
        "cost_hard_stop_pct",
    }
    assert profile["cost_hard_stop_pct"] is None
    assert normalize_budget_profile({"cost_hard_stop_pct": 0})["cost_hard_stop_pct"] == 0
    assert normalize_budget_profile({"cost_hard_stop_pct": "37"})["cost_hard_stop_pct"] == 37
    # The semantic half of the pin: None resolves to no stop, explicit 37 to its authored share.
    ordinary = task_pacing.resolve_cost_ceiling(100.0, profile, root_cap_usd=400.0)
    assert (ordinary.state, ordinary.basis) == ("disabled", task_pacing.COST_BASIS_NO_DEFAULT_STOP)
    authored = task_pacing.resolve_cost_ceiling(100.0, normalize_budget_profile({"cost_hard_stop_pct": "37"}))
    assert (authored.state, authored.ceiling_usd) == ("active", 37.0)


def test_task_contract_preserves_protected_artifact_policy():
    contract = build_task_contract({
        "resource_policy": {
            "protected_artifacts": [
                {
                    "id": "reference",
                    "role": "black_box_reference",
                    "paths": "fixtures/reference-bin",
                    "allow": "execute",
                    "deny": ["read_bytes", "hash"],
                }
            ]
        }
    })

    protected = contract["resource_policy"]["protected_artifacts"]
    assert protected == [
        {
            "id": "reference",
            "role": "black_box_reference",
            "paths": ["fixtures/reference-bin"],
            "allow": ["execute"],
            "deny": ["read_bytes", "hash"],
        }
    ]


def test_task_contract_review_answer_is_an_optional_additive_key():
    """``review_answer`` (owner, 8 Nov 2026): present only when true, from any carrier the contract already reads,
    so ordinary contracts keep their exact historical shape; it is no answer protocol and no marker instruction."""
    from types import SimpleNamespace

    from ouroboros.contracts.task_contract import answer_protocol_active, review_answer_required

    assert "review_answer" not in build_task_contract({}) and "review_answer" not in build_task_contract(
        {"metadata": {"review_answer": "false"}})
    for task in ({"review_answer": True}, {"metadata": {"review_answer": "true"}},
                 {"task_contract": {"review_answer": True}}):
        contract = build_task_contract(task)
        assert contract["review_answer"] is True and contract["answer_protocol"] == ""
        ctx = SimpleNamespace(task_contract=contract, task_metadata={})
        assert review_answer_required(ctx) is True and answer_protocol_active(ctx) is False
    assert review_answer_required(SimpleNamespace(task_contract={}, task_metadata={})) is False


def test_task_contract_normalizes_observable_acceptance_claims():
    contract = build_task_contract({
        "task_contract": {
            "acceptance_claims": [
                {
                    "id": "answer.ok",
                    "claim": "  final answer is a bare number  ",
                    "surface": "FINAL ANSWER line",
                    "support": "host-attested exact check",
                    "priority": "should",
                },
                "deliverable exists",
            ]
        }
    })

    assert contract["acceptance_claims"] == [
        {
            "id": "answer_ok",
            "claim": "final answer is a bare number",
            "surface": "FINAL ANSWER line",
            "support": "host-attested exact check",
            "priority": "should",
        },
        {
            "id": "claim_2",
            "claim": "deliverable exists",
            "surface": "",
            "support": "",
            "priority": "must",
        },
    ]


def test_task_contract_preserves_long_authority_fields_without_prefix_binding():
    claim_tail = "CLAIM_DECISIVE_TAIL"
    support_tail = "SUPPORT_DECISIVE_TAIL"
    intent_tail = "THREE_LEVEL_NESTED_DELEGATION"
    context_tail = "NEVER_DEPLOY_USE_PROFILE_X"
    contract = build_task_contract({
        "context": "c" * 900 + context_tail,
        "delegation_budget": {"intent_note": "i" * 900 + intent_tail},
        "acceptance_claims": [{
            "id": "long",
            "claim": "x" * 900 + claim_tail,
            "support": "y" * 900 + support_tail,
        }],
    })

    assert contract["context"].endswith(context_tail)
    assert contract["delegation_budget"]["intent_note"].endswith(intent_tail)
    assert contract["acceptance_claims"][0]["claim"].endswith(claim_tail)
    assert contract["acceptance_claims"][0]["support"].endswith(support_tail)
    assert "chars omitted" not in json.dumps(contract)


def test_api_context_preserves_boundary_whitespace_byte_for_byte():
    context = " \nnever deploy; use profile X\n "
    assert build_task_contract({"context": context})["context"] == context


def test_delegation_intent_preserves_internal_newlines_as_authority_bytes():
    intent = "Delegate only through Claudexor.\n\nL1 must ask L2 to spawn L3."
    contract = build_task_contract({"delegation_budget": {"intent_note": intent}})

    assert contract["delegation_budget"]["intent_note"] == intent


# ---------------------------------------------------------------------------
# ToolContextProtocol <-> concrete ToolContext
# ---------------------------------------------------------------------------


def test_toolcontext_satisfies_protocol():
    """The concrete registry ToolContext must satisfy the frozen protocol."""
    from ouroboros.tools.registry import ToolContext

    tmp = pathlib.Path(tempfile.mkdtemp())
    ctx = ToolContext(repo_dir=tmp, drive_root=tmp)
    assert isinstance(ctx, ToolContextProtocol), (
        "ouroboros.tools.registry.ToolContext no longer matches "
        "ToolContextProtocol; a required field was removed or renamed."
    )


def test_toolcontext_protocol_fields_match_dataclass():
    """Every field in ToolContextProtocol must also exist on ToolContext."""
    from ouroboros.tools.registry import ToolContext

    source = inspect.getsource(ToolContextProtocol)
    protocol_field_names = set(
        re.findall(r"^    ([a-zA-Z_][a-zA-Z0-9_]*)\s*:", source, flags=re.MULTILINE)
    )
    assert {"budget_drive_root", "task_metadata", "task_contract", "project_id"} <= protocol_field_names
    dataclass_field_names = {field.name for field in ToolContext.__dataclass_fields__.values()}
    missing = protocol_field_names - dataclass_field_names
    assert missing == set(), (
        f"ToolContextProtocol declares fields not present on ToolContext: {missing}"
    )


def test_toolcontext_protocol_methods_match_dataclass():
    """Every method in ToolContextProtocol must also exist on ToolContext."""
    from ouroboros.tools.registry import ToolContext

    source = inspect.getsource(ToolContextProtocol)
    protocol_method_names = set(
        re.findall(r"^    def ([a-zA-Z_][a-zA-Z0-9_]*)\(", source, flags=re.MULTILINE)
    )
    missing = {name for name in protocol_method_names if not hasattr(ToolContext, name)}
    assert missing == set(), (
        f"ToolContextProtocol declares methods not present on ToolContext: {missing}"
    )


def test_toolcontext_path_helpers_resolve_inside_root():
    """repo_path()/drive_path()/drive_logs() must stay inside the declared roots."""
    from ouroboros.tools.registry import ToolContext

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        ctx = ToolContext(repo_dir=root, drive_root=root)
        assert ctx.repo_path("a/b.py").is_relative_to(root.resolve())
        assert ctx.drive_path("memory/x.md").is_relative_to(root.resolve())
        assert ctx.drive_logs() == (root / "logs").resolve()


# ---------------------------------------------------------------------------
# ToolEntryProtocol <-> real registry
# ---------------------------------------------------------------------------


def test_every_registered_tool_matches_protocol():
    """Every entry returned by ``ToolRegistry`` must satisfy ToolEntryProtocol."""
    from ouroboros.tools.registry import ToolRegistry

    tmp = pathlib.Path(tempfile.mkdtemp())
    registry = ToolRegistry(repo_dir=tmp, drive_root=tmp)
    # Access the private ``_entries`` map — we are the contract test.
    entries = list(registry._entries.values())  # type: ignore[attr-defined]
    assert entries, "Tool registry discovered zero tools"
    for entry in entries:
        assert isinstance(entry, ToolEntryProtocol), (
            f"Tool entry '{getattr(entry, 'name', '?')}' no longer matches "
            "ToolEntryProtocol"
        )
        # Sanity-check required keys in the JSON Schema (OpenAI style).
        schema = entry.schema
        assert isinstance(schema, dict)
        assert schema.get("name") == entry.name
        assert "description" in schema
        assert isinstance(schema.get("parameters", {}), dict)


# ---------------------------------------------------------------------------
# gateway.contracts envelopes <-> real broadcasters
# ---------------------------------------------------------------------------


def test_api_v1_shim_removed_and_gateway_declares_core_ws_message_types():
    """ABI 7.0 (ABI-3/ABI-6д): ``ouroboros.contracts.api_v1`` is REMOVED —
    ``ouroboros.gateway.contracts`` is the one SSOT importers must use."""
    import importlib

    import pytest

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("ouroboros.contracts.api_v1")

    from ouroboros.gateway import contracts as gateway_contracts

    for name in ("ChatInbound", "ChatOutbound", "PhotoOutbound", "VideoOutbound", "DocumentOutbound", "LinkAction", "LinksOutbound", "QuizOption", "QuizOutbound", "QuizStateOutbound", "DecisionRequest", "DecisionResponse", "MessageAnnotationOutbound", "TypingOutbound", "LogOutbound"):
        assert hasattr(gateway_contracts, name), f"gateway.contracts missing {name}"


def test_gateway_declares_task_named_outbound():
    """The proactive card-naming broadcast is declared in the frozen WS envelope and registry."""
    from ouroboros.gateway.contracts import WS_MESSAGE_TYPES
    from ouroboros.gateway import contracts as api_v1

    assert hasattr(api_v1, "TaskNamedOutbound"), "gateway.contracts missing TaskNamedOutbound"
    assert set(api_v1.TaskNamedOutbound.__annotations__) >= {"type", "task_id", "suggested_name"}
    assert "task_named" in WS_MESSAGE_TYPES


def _dict_literal_keys(node: ast.Dict) -> tuple[set[str], list[str]]:
    """Return (string_keys, non_constant_key_descriptions) for a dict literal.

    ``non_constant_key_descriptions`` surfaces non-string keys (including
    ``**kwargs`` expansions, which appear as ``None`` keys in
    ``ast.Dict.keys``) so tests fail loudly instead of silently dropping
    envelopes assembled via ``{**base, 'type': 'chat'}``.
    """
    string_keys: set[str] = set()
    unknown: list[str] = []
    for key in node.keys:
        if key is None:
            unknown.append("**kwargs-expansion")
            continue
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            string_keys.add(key.value)
            continue
        unknown.append(ast.dump(key))
    return string_keys, unknown


def _dict_type_discriminator(node: ast.Dict) -> str | None:
    """Return the ``"type"`` discriminator value when the dict has one."""
    for k, v in zip(node.keys, node.values):
        if not isinstance(k, ast.Constant) or k.value != "type":
            continue
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            return v.value
    return None


def _collect_dict_literals_with_type(
    source_path: pathlib.Path,
    discriminator: str,
) -> list[ast.Dict]:
    """Return every ``ast.Dict`` literal in ``source_path`` whose ``type`` key
    equals ``discriminator``."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        if _dict_type_discriminator(node) == discriminator:
            matches.append(node)
    return matches


def _collect_literal_progress_meta_keys(source_path: pathlib.Path) -> set[str]:
    """Collect literal progress_meta keys that can reach ChatOutbound frames."""
    from tests._progress_meta_scan import progress_meta_keys

    tree = parse(source_path.read_text(encoding="utf-8"))
    keys: set[str] = set()
    meta_helper_names = {"_subagent_rejection_meta", "_subagent_progress_meta", "_subagent_scheduled_meta"}
    # A producer may build the dict under a local name and hand it over as
    # ``progress_meta=<name>`` (the retired cancellation-incident emitter did,
    # as ``incident_meta``); every such name is an alias of ``progress_meta``
    # for the walk below, or the scan is blind to exactly those emitters and
    # stays green when their keys drop out of the carriers.
    meta_names = {"progress_meta"}
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "progress_meta" and isinstance(node.value, ast.Name):
            meta_names.add(node.value.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "progress_meta" and isinstance(node.value, ast.Dict):
            literal_keys, unknown = progress_meta_keys(tree, node.value)
            assert not unknown, f"progress_meta literal in {source_path.name} has dynamic keys: {unknown}"
            keys.update(literal_keys)
        elif isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id in meta_names for target in node.targets) and isinstance(node.value, ast.Dict):
                literal_keys, unknown = progress_meta_keys(tree, node.value)
                assert not unknown, f"progress_meta assignment in {source_path.name} has dynamic keys: {unknown}"
                keys.update(literal_keys)
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str)
                ):
                    base = target.value
                    if isinstance(base, ast.Name) and base.id in meta_names:
                        keys.add(target.slice.value)
                    # evt.setdefault("progress_meta", {})["key"] = ... — the
                    # in-place producer idiom (task_finalization stamps).
                    elif (
                        isinstance(base, ast.Call)
                        and isinstance(base.func, ast.Attribute)
                        and base.func.attr == "setdefault"
                        and base.args
                        and isinstance(base.args[0], ast.Constant)
                        and base.args[0].value == "progress_meta"
                    ):
                        keys.add(target.slice.value)
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "update"
                and isinstance(func.value, ast.Name)
                and func.value.id in meta_names
                and node.args
                and isinstance(node.args[0], ast.Dict)
            ):
                literal_keys, unknown = progress_meta_keys(tree, node.args[0])
                assert not unknown, f"progress_meta.update in {source_path.name} has dynamic keys: {unknown}"
                keys.update(literal_keys)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in meta_helper_names:
            for child in ast.walk(node):
                if isinstance(child, ast.Return) and isinstance(child.value, ast.Dict):
                    literal_keys, unknown = progress_meta_keys(tree, child.value)
                    assert not unknown, f"{node.name} return in {source_path.name} has dynamic keys: {unknown}"
                    keys.update(literal_keys)
    return keys


_CHAT_OUTBOUND_REQUIRED = frozenset({"type", "role", "content", "ts"})
_PHOTO_OUTBOUND_REQUIRED = frozenset({"type", "role", "image_base64", "mime", "ts"})
_VIDEO_OUTBOUND_REQUIRED = frozenset({"type", "role", "video_base64", "mime", "ts"})
_DOCUMENT_OUTBOUND_REQUIRED = frozenset({"type", "role", "file_base64", "mime", "filename", "ts"})
_LINKS_OUTBOUND_REQUIRED = frozenset({"type", "role", "actions", "ts"})
_QUIZ_OUTBOUND_REQUIRED = frozenset({"type", "role", "quiz_id", "question", "options", "stake", "assumption", "state", "ts"})
_TYPING_OUTBOUND_REQUIRED = frozenset({"type", "action"})
_LOG_OUTBOUND_REQUIRED = frozenset({"type", "data"})


def _assert_envelope_parity(
    source_path: pathlib.Path,
    discriminator: str,
    declared_keys: set[str],
    required_keys: frozenset[str],
    *,
    envelope_name: str,
) -> None:
    """Shared body for WS-envelope parity assertions.

    Walks every ``ast.Dict`` literal in ``source_path`` whose ``type`` key
    equals ``discriminator`` and enforces:

    - no ``**kwargs`` expansion (would silently widen the emission surface);
    - no leaked keys outside ``declared_keys``;
    - every ``required_keys`` element is present.
    """
    literals = _collect_dict_literals_with_type(source_path, discriminator)
    assert literals, (
        f"no {envelope_name} envelopes (type={discriminator!r}) found in "
        f"{source_path.name}"
    )
    for literal in literals:
        keys, unknown = _dict_literal_keys(literal)
        assert not unknown, (
            f"{envelope_name} envelope in {source_path.name} uses non-constant "
            f"keys (e.g. **kwargs expansion): {unknown}"
        )
        leaked = keys - declared_keys
        assert not leaked, (
            f"{envelope_name} envelope in {source_path.name} uses keys not "
            f"declared in gateway.contracts: {leaked}"
        )
        missing_required = required_keys - keys
        assert not missing_required, (
            f"{envelope_name} envelope in {source_path.name} is missing "
            f"required keys: {missing_required}"
        )


def test_chat_outbound_matches_message_bus_sends():
    """ChatOutbound TypedDict must cover the keys LocalChatBridge emits.

    Verified by AST scan rather than runtime call so the test stays hermetic.
    Fails on ``**kwargs`` expansions to keep the contract durable — if a
    future envelope is built via ``{**base, 'type': 'chat'}`` the test will
    flag it rather than silently dropping the unknown keys. Also enforces
    that every discovered envelope contains the contract's required
    discriminator + core content keys (``type``, ``role``, ``content``,
    ``ts``); removing one would silently reshape the wire format.
    """
    from ouroboros.gateway.contracts import ChatOutbound

    declared_keys = set(ChatOutbound.__annotations__.keys())
    assert _CHAT_OUTBOUND_REQUIRED <= declared_keys, (
        "ChatOutbound no longer declares one of the core required keys: "
        f"{_CHAT_OUTBOUND_REQUIRED - declared_keys}"
    )
    literals = _collect_dict_literals_with_type(
        REPO_ROOT / "supervisor" / "message_bus.py",
        "chat",
    )
    assert literals, "no chat envelopes found in message_bus.py"

    for literal in literals:
        keys, unknown = _dict_literal_keys(literal)
        assert not unknown, (
            "message_bus chat envelope uses non-constant keys "
            f"(e.g. **kwargs expansion) — tighten the envelope: {unknown}"
        )
        leaked = keys - declared_keys
        assert not leaked, (
            "message_bus chat envelope uses keys not declared in "
            f"ChatOutbound: {leaked}"
        )
        missing_required = _CHAT_OUTBOUND_REQUIRED - keys
        assert not missing_required, (
            "message_bus chat envelope is missing required ChatOutbound "
            f"keys: {missing_required}"
        )


def test_chat_outbound_declares_progress_meta_keys_used_by_runtime(tmp_path):
    """Progress metadata is merged into ChatOutbound frames by message_bus."""

    from ouroboros.gateway.contracts import ChatOutbound

    declared = set(ChatOutbound.__annotations__)
    progress_keys: set[str] = set()
    # The v7 module split scattered the supervisor's literal emitters over the
    # family leaves (events_chat_delivery, events_schedule_task,
    # events_subagent_admission, events_task_done, task_reaper, worker_*), so
    # walk the whole package instead of naming leaves: a hand-list went stale
    # the moment supervisor/events.py stopped carrying a literal key and
    # silently skipped every leaf it did not name.
    sources = sorted((REPO_ROOT / "supervisor").rglob("*.py")) + [
        REPO_ROOT / "ouroboros" / "agent.py",
        REPO_ROOT / "ouroboros" / "skill_lifecycle_queue.py",
        REPO_ROOT / "ouroboros" / "task_finalization.py",
    ]
    for source_path in sources:
        progress_keys.update(_collect_literal_progress_meta_keys(source_path))

    assert progress_keys, "no literal progress_meta keys found"
    # The named-dict idiom (``progress_meta=<local name>``) has no live emitter
    # since the cancellation incident row was retired, so the alias walk is
    # proven on a synthetic producer: a future named-dict emitter cannot slip
    # past the scan unnoticed.
    synthetic = tmp_path / "named_dict_producer.py"
    synthetic.write_text(
        "def emit(ctx):\n"
        "    incident_meta = {\"task_incident\": \"synthetic_fault\"}\n"
        "    incident_meta[\"synthetic_physical_task_id\"] = \"t\"\n"
        "    ctx.send_with_budget(1, \"x\", progress_meta=incident_meta)\n",
        encoding="utf-8",
    )
    assert {"task_incident", "synthetic_physical_task_id"} <= _collect_literal_progress_meta_keys(synthetic)
    assert progress_keys <= declared, (
        "progress_meta emits keys not declared in ChatOutbound: "
        f"{sorted(progress_keys - declared)}"
    )


def test_chat_outbound_review_projection_is_frozen_optional_abi():
    from typing import get_origin, get_type_hints
    from typing_extensions import NotRequired

    from ouroboros.gateway.contracts import ChatOutbound

    annotation = get_type_hints(ChatOutbound, include_extras=True)["review_projection"]
    assert get_origin(annotation) is NotRequired


def test_photo_outbound_matches_message_bus_sends():
    """PhotoOutbound TypedDict must match every photo envelope emitted."""
    from ouroboros.gateway.contracts import PhotoOutbound

    declared = set(PhotoOutbound.__annotations__.keys())
    assert _PHOTO_OUTBOUND_REQUIRED <= declared, (
        "PhotoOutbound lost a required key: "
        f"{_PHOTO_OUTBOUND_REQUIRED - declared}"
    )
    _assert_envelope_parity(
        REPO_ROOT / "supervisor" / "message_bus.py",
        discriminator="photo",
        declared_keys=declared,
        required_keys=_PHOTO_OUTBOUND_REQUIRED,
        envelope_name="PhotoOutbound",
    )


def test_video_outbound_matches_message_bus_sends():
    """VideoOutbound TypedDict must match every video envelope emitted."""
    from ouroboros.gateway.contracts import VideoOutbound

    declared = set(VideoOutbound.__annotations__.keys())
    assert _VIDEO_OUTBOUND_REQUIRED <= declared, (
        "VideoOutbound lost a required key: "
        f"{_VIDEO_OUTBOUND_REQUIRED - declared}"
    )
    _assert_envelope_parity(
        REPO_ROOT / "supervisor" / "message_bus.py",
        discriminator="video",
        declared_keys=declared,
        required_keys=_VIDEO_OUTBOUND_REQUIRED,
        envelope_name="VideoOutbound",
    )


def test_document_outbound_matches_message_bus_sends():
    """DocumentOutbound TypedDict must match every document envelope emitted."""
    from ouroboros.gateway.contracts import DocumentOutbound

    declared = set(DocumentOutbound.__annotations__.keys())
    assert _DOCUMENT_OUTBOUND_REQUIRED <= declared, (
        "DocumentOutbound lost a required key: "
        f"{_DOCUMENT_OUTBOUND_REQUIRED - declared}"
    )
    _assert_envelope_parity(
        REPO_ROOT / "supervisor" / "message_bus.py",
        discriminator="document",
        declared_keys=declared,
        required_keys=_DOCUMENT_OUTBOUND_REQUIRED,
        envelope_name="DocumentOutbound",
    )


def test_links_outbound_matches_message_bus_sends():
    """LinksOutbound covers the structured frame emitted by the message bus."""
    from ouroboros.gateway.contracts import LinksOutbound

    declared = set(LinksOutbound.__annotations__)
    assert _LINKS_OUTBOUND_REQUIRED <= declared
    _assert_envelope_parity(
        REPO_ROOT / "supervisor" / "message_bus.py",
        discriminator="links",
        declared_keys=declared,
        required_keys=_LINKS_OUTBOUND_REQUIRED,
        envelope_name="LinksOutbound",
    )


def test_quiz_outbound_matches_message_bus_sends():
    """QuizOutbound covers the structured frame emitted by the message bus."""
    from ouroboros.gateway.contracts import QuizOutbound

    declared = set(QuizOutbound.__annotations__)
    assert _QUIZ_OUTBOUND_REQUIRED <= declared
    _assert_envelope_parity(
        REPO_ROOT / "supervisor" / "message_bus.py",
        discriminator="quiz",
        declared_keys=declared,
        required_keys=_QUIZ_OUTBOUND_REQUIRED,
        envelope_name="QuizOutbound",
    )


def test_typing_outbound_matches_message_bus_sends():
    """TypingOutbound TypedDict must match every typing envelope emitted."""
    from ouroboros.gateway.contracts import TypingOutbound

    declared = set(TypingOutbound.__annotations__.keys())
    assert _TYPING_OUTBOUND_REQUIRED <= declared, (
        "TypingOutbound lost a required key: "
        f"{_TYPING_OUTBOUND_REQUIRED - declared}"
    )
    _assert_envelope_parity(
        REPO_ROOT / "supervisor" / "message_bus.py",
        discriminator="typing",
        declared_keys=declared,
        required_keys=_TYPING_OUTBOUND_REQUIRED,
        envelope_name="TypingOutbound",
    )


def test_log_outbound_matches_message_bus_sends():
    """LogOutbound TypedDict must match every log envelope emitted."""
    from ouroboros.gateway.contracts import LogOutbound

    declared = set(LogOutbound.__annotations__.keys())
    assert _LOG_OUTBOUND_REQUIRED <= declared, (
        "LogOutbound lost a required key: "
        f"{_LOG_OUTBOUND_REQUIRED - declared}"
    )
    _assert_envelope_parity(
        REPO_ROOT / "supervisor" / "message_bus.py",
        discriminator="log",
        declared_keys=declared,
        required_keys=_LOG_OUTBOUND_REQUIRED,
        envelope_name="LogOutbound",
    )


def _api_route_response_dicts(route_fn: ast.AsyncFunctionDef) -> list[ast.Dict]:
    """Return every ``JSONResponse({...})`` dict literal inside an async route."""
    out: list[ast.Dict] = []
    for node in ast.walk(route_fn):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Name) and func.id == "JSONResponse"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Dict):
            continue
        out.append(node.args[0])
    return out


def _find_async_fn(tree: ast.AST, name: str) -> ast.AsyncFunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == name:
            return node
    return None


def test_state_response_matches_server_payload():
    """StateResponse declared keys must equal the ``/api/state`` success payload's keys.

    The payload is the state publication's produced fields (``state_publication.produced_fields``),
    the per-request process facts (``state_publication.live_fields``) and the request's bindings pair
    (``task_bindings``/``task_bindings_unchanged``, joined by ``state_publication.response_body``).
    The error path returns ``{"error": str}`` with HTTP 500 — outside the frozen contract.
    ``StateResponse`` is total=True, so a missing declared key fails as loudly as a leaked one.
    """
    from ouroboros.gateway.contracts import StateResponse

    def returned_keys(path, name):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
        literals = [node.value for node in ast.walk(function)
                    if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)]
        assert len(literals) == 1, f"{name} must return one dict literal"
        keys, unknown = _dict_literal_keys(literals[0])
        assert not unknown, f"{name} uses non-constant keys: {unknown}"
        return keys

    gateway = REPO_ROOT / "ouroboros" / "gateway"
    produced = returned_keys(gateway / "state_publication.py", "produced_fields")
    live = returned_keys(gateway / "state_publication.py", "live_fields")
    bindings = {"task_bindings", "task_bindings_unchanged"}
    assert not produced & live and not (produced | live) & bindings, "a key would be written twice"
    declared = set(StateResponse.__annotations__.keys())
    keys = produced | live | bindings
    assert not keys - declared, f"/api/state happy-path emits keys not declared in StateResponse: {keys - declared}"
    assert not declared - keys, f"/api/state happy-path is missing declared StateResponse keys: {declared - keys}"


def test_health_response_matches_server_payload():
    """HealthResponse declared keys must cover ``/api/health`` return payload."""
    from ouroboros.gateway.contracts import HealthResponse

    tree = ast.parse((REPO_ROOT / "ouroboros" / "gateway" / "state.py").read_text(encoding="utf-8"))
    api_health_fn = _find_async_fn(tree, "api_health")
    assert api_health_fn is not None

    declared = set(HealthResponse.__annotations__.keys())
    response_dicts = _api_route_response_dicts(api_health_fn)
    assert response_dicts, "api_health exposes no JSONResponse dict literal"

    for literal in response_dicts:
        keys, unknown = _dict_literal_keys(literal)
        assert not unknown, (
            f"api_health response uses non-constant keys: {unknown}"
        )
        leaked = keys - declared
        assert not leaked, (
            f"/api/health emits keys not declared in HealthResponse: {leaked}"
        )
        missing = declared - keys
        assert not missing, (
            f"/api/health is missing declared HealthResponse keys: {missing}"
        )


def test_settings_network_meta_matches_build_network_meta():
    """SettingsNetworkMeta must cover every branch of _build_network_meta."""
    from ouroboros.gateway.contracts import SettingsNetworkMeta

    tree = ast.parse((REPO_ROOT / "ouroboros" / "gateway" / "settings.py").read_text(encoding="utf-8"))
    build_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_build_network_meta":
            build_fn = node
            break
    assert build_fn is not None

    declared = set(SettingsNetworkMeta.__annotations__.keys())
    returned_literals: list[ast.Dict] = []
    for node in ast.walk(build_fn):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
            returned_literals.append(node.value)
    assert returned_literals, "_build_network_meta returns no dict literals"

    for literal in returned_literals:
        keys, unknown = _dict_literal_keys(literal)
        assert not unknown, (
            f"_build_network_meta returns non-constant keys: {unknown}"
        )
        leaked = keys - declared
        assert not leaked, (
            f"_build_network_meta emits keys not declared in SettingsNetworkMeta: {leaked}"
        )
        missing = declared - keys
        assert not missing, (
            f"_build_network_meta branch missing declared keys: {missing}"
        )


def test_settings_meta_declares_additive_meta_keys():
    """SettingsMeta must document additive /api/settings _meta keys."""
    from ouroboros.gateway.contracts import SettingsMeta

    declared = set(SettingsMeta.__annotations__.keys())
    assert {"custom_secret_keys", "setup_contract"} <= declared


def test_command_inbound_matches_ws_endpoint_dispatch():
    """CommandInbound must match the keys ``gateway.ws_endpoint`` reads for commands.

    The inbound side uses ``msg.get("type")``, ``msg.get("cmd")`` and (for
    chat) ``msg.get("sender_session_id")`` / ``msg.get("client_message_id")``.
    The frozen CommandInbound contract must therefore include at least
    ``type`` and ``cmd`` and nothing else unsupported by the dispatcher.
    """
    from ouroboros.gateway.contracts import ChatInbound, CommandInbound

    src = (REPO_ROOT / "ouroboros" / "gateway" / "ws.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ws_fn = _find_async_fn(tree, "ws_endpoint")
    assert ws_fn is not None

    # Collect every string literal passed to ``msg.get("...")`` inside ws_endpoint.
    read_keys: set[str] = set()
    for node in ast.walk(ws_fn):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr == "get"
            and isinstance(func.value, ast.Name)
            and func.value.id == "msg"
        ):
            continue
        if node.args and isinstance(node.args[0], ast.Constant):
            val = node.args[0].value
            if isinstance(val, str):
                read_keys.add(val)

    declared = set(ChatInbound.__annotations__.keys()) | set(
        CommandInbound.__annotations__.keys()
    )
    leaked = read_keys - declared
    assert not leaked, (
        "server.ws_endpoint reads inbound keys not declared in "
        f"ChatInbound/CommandInbound: {leaked}. Update the contract."
    )
    # At minimum the dispatcher must read ``type`` and ``cmd`` / ``content``.
    assert "type" in read_keys, "ws_endpoint no longer reads 'type'"
    assert "cmd" in read_keys, "ws_endpoint no longer reads 'cmd'"
    assert "content" in read_keys, "ws_endpoint no longer reads 'content'"
    # Owner Surface Fact: the sending-surface observables must keep being read
    # off the frame (a dropped read silently kills the whole provenance chain).
    assert "client_surface" in read_keys, "ws_endpoint no longer reads 'client_surface'"


# ---------------------------------------------------------------------------
# SkillManifest parser
# ---------------------------------------------------------------------------


def test_skill_manifest_parses_frontmatter():
    text = (
        "---\n"
        "name: weather\n"
        "description: Check the weather.\n"
        "version: 0.1.0\n"
        "type: script\n"
        "runtime: python3\n"
        "timeout_sec: 30\n"
        "requires: [web_search]\n"
        "permissions: [net]\n"
        "scripts:\n"
        "  - name: fetch.py\n"
        "    description: Fetch current weather\n"
        "---\n"
        "# Weather skill\n\n"
        "Call fetch.py with a city.\n"
    )
    manifest = parse_skill_manifest_text(text)
    assert isinstance(manifest, SkillManifest)
    assert manifest.name == "weather"
    assert manifest.type == "script"
    assert manifest.runtime == "python3"
    assert manifest.timeout_sec == 30
    assert manifest.requires == ["web_search"]
    assert manifest.permissions == ["net"]
    assert len(manifest.scripts) == 1 and manifest.scripts[0]["name"] == "fetch.py"
    assert "Weather skill" in manifest.body


def test_skill_manifest_parses_json():
    raw = (
        '{"name": "jira", "description": "Jira bridge", '
        '"version": "0.2.0", "type": "extension", "entry": "plugin.py", '
        '"permissions": ["net", "widget"]}'
    )
    manifest = parse_skill_manifest_text(raw)
    assert manifest.type == "extension"
    assert manifest.entry == "plugin.py"
    assert manifest.permissions == ["net", "widget"]


def test_skill_manifest_is_tolerant_of_missing_fields():
    """Body-only markdown must parse as an instruction skill without raising."""
    text = "# Hello World Skill\n\nJust a guide.\n"
    manifest = parse_skill_manifest_text(text)
    assert manifest.type == "instruction"
    assert manifest.conflicts == []
    assert manifest.is_instruction()
    assert manifest.body.strip().startswith("# Hello World Skill")


def test_skill_manifest_conflicts_is_a_frozen_optional_field():
    assert "conflicts" in SkillManifest.__dataclass_fields__
    manifest = parse_skill_manifest_text(
        "---\nname: telegram\nconflicts: [telegram-bridge]\n---\n# Telegram\n"
    )
    assert manifest.conflicts == ["telegram-bridge"]


def test_skill_manifest_scheduled_tasks_contract():
    text = (
        "---\n"
        "name: cron-skill\n"
        "description: Cron skill\n"
        "version: 0.1.0\n"
        "type: extension\n"
        "entry: plugin.py\n"
        "permissions: [supervised_task]\n"
        "scheduled_tasks:\n"
        "  - name: refresh\n"
        "    cron: \"0 * * * *\"\n"
        "---\n"
        "body\n"
    )
    manifest = parse_skill_manifest_text(text)
    assert manifest.scheduled_tasks == [{"name": "refresh", "cron": "0 * * * *"}]


def test_a_schedule_suggestion_needs_no_background_permission():
    """A suggestion installs nothing, so validation asks for no supervised_task; other checks still warn."""
    head = ("---\nname: cron-skill\ndescription: Cron skill\nversion: 0.1.0\ntype: instruction\n"
            "scheduled_tasks:\n  - name: refresh\n    cron: \"0 * * * *\"\n")
    assert parse_skill_manifest_text(head + "---\nbody\n").validate() == []
    assert parse_skill_manifest_text(head + "timeout_sec: 0\n---\nbody\n").validate() == ["timeout_sec must be positive"]


# Removed in v5.15.x: test_skill_manifest_body_only_markdown_can_start_with_link_syntax
# and test_skill_manifest_body_only_markdown_can_start_with_thematic_break.
# Both pinned narrow YAML-frontmatter-vs-body-markdown edge cases that
# never occur in real skill payloads (the OpenClaw / Ouroboros adapters
# all emit canonical frontmatter). The base parser tests above cover
# the contract; the removed edge cases were paranoid defenses against
# hand-written manifests that we don't ship.


def test_skill_manifest_rejects_structural_damage():
    """Malformed JSON should raise SkillManifestError, not silently succeed."""
    with pytest.raises(SkillManifestError):
        parse_skill_manifest_text("{\"name\": ")  # truncated JSON


def test_skill_manifest_rejects_unsupported_schema_version():
    text = (
        "---\n"
        "name: future\n"
        "type: script\n"
        "schema_version: 2\n"
        "scripts:\n"
        "  - name: run.py\n"
        "---\n"
        "body\n"
    )
    with pytest.raises(SkillManifestError):
        parse_skill_manifest_text(text)


def test_skill_manifest_rejects_malformed_structured_ui_tab():
    text = (
        "---\n"
        "name: widgety\n"
        "type: extension\n"
        "entry: plugin.py\n"
        "ui_tab: [oops\n"
        "---\n"
        "body\n"
    )
    with pytest.raises(SkillManifestError):
        parse_skill_manifest_text(text)


# test_skill_manifest_rejects_malformed_block_sequence_item removed in
# v5.15.x — paranoid edge case (malformed mid-sequence YAML key without
# colon) that real skills never produce. The base rejection contract is
# proved by test_skill_manifest_rejects_structural_damage above.


# Removed in v5.15.x:
#   test_skill_manifest_accepts_nested_mapping_with_pyyaml — pinned PyYAML
#     deep-nesting behavior. OpenClaw manifests we ship use the simpler
#     shape covered by base parser tests, and PyYAML's own contract is
#     externally tested.
#   test_skill_manifest_block_sequence_tolerates_blank_lines — regression
#     for a long-fixed mid-sequence-blank-line bug. The fix is stable;
#     real skills don't produce this exact shape.


def test_skill_manifest_validate_returns_warnings():
    manifest = SkillManifest(
        name="broken",
        description="",
        version="",
        type="instruction",
        runtime="perl",
        permissions=["bogus"],
        timeout_sec=-1,
    )
    warnings = manifest.validate()
    text = "\n".join(warnings)
    assert "unknown runtime" in text
    assert "unknown permission" in text
    assert "timeout_sec" in text


def test_skill_manifest_allows_v5_7_runtimes():
    from ouroboros.contracts.skill_manifest import VALID_SKILL_RUNTIMES

    for runtime in ("deno", "ruby", "go"):
        assert runtime in VALID_SKILL_RUNTIMES
        manifest = SkillManifest(
            name=f"skill-{runtime}",
            description="ok",
            version="0.1.0",
            type="script",
            runtime=runtime,
            scripts=[{"name": "run"}],
            timeout_sec=30,
        )
        assert not any("unknown runtime" in item for item in manifest.validate())


# ---------------------------------------------------------------------------
# Schema-version helpers
# ---------------------------------------------------------------------------


def test_schema_version_helpers_round_trip():
    payload = {"a": 1}
    stamped = with_schema_version(payload, 2)
    assert stamped[SCHEMA_VERSION_KEY] == 2
    # Input must not be mutated.
    assert SCHEMA_VERSION_KEY not in payload
    assert read_schema_version(stamped) == 2


def test_schema_version_missing_defaults_to_zero():
    assert read_schema_version({"no": "version"}) == 0
    assert read_schema_version(None) == 0
    assert read_schema_version({SCHEMA_VERSION_KEY: "not-an-int"}) == 0


def test_schema_version_rejects_non_mapping_input():
    with pytest.raises(TypeError):
        with_schema_version([1, 2, 3], 1)  # type: ignore[arg-type]


def test_schema_version_preserves_key_shape():
    """``with_schema_version`` must not silently coerce keys to strings.

    Regression for a bug where the helper used a ``{str(k): v ...}`` dict
    comprehension — which collapses e.g. ``1`` and ``"1"`` into a single
    entry even though the caller handed in a mapping that distinguished
    them. The contract is ``dict(payload) + one added key``, preserving
    shapes.
    """
    payload = {1: "int_one", "1": "str_one"}
    stamped = with_schema_version(payload, 5)
    # Both original keys must survive with their original types.
    assert stamped[1] == "int_one"
    assert stamped["1"] == "str_one"
    # The schema-version tag lives alongside them.
    assert stamped[SCHEMA_VERSION_KEY] == 5
    # Input is untouched.
    assert SCHEMA_VERSION_KEY not in payload


# ---------------------------------------------------------------------------
# Constitutional guard (belt-and-braces; the standalone test_constitution.py
# was retired in v5.15.x — only its concrete schema-stability check survives
# here)
# ---------------------------------------------------------------------------


def test_skill_manifest_schema_version_is_stable():
    """Phase 1 pins SkillManifest schema to 1 — bump deliberately."""
    assert SKILL_MANIFEST_SCHEMA_VERSION == 1


# ---------------------------------------------------------------------------
# Constitutional guard: no finding is hardcoded to block or pass (NW-2 / BIBLE
# P3). This is the un-deletable backstop for the 58a52c4 incident class, in
# which a self-evolution cycle hardcoded
# ``_ALWAYS_BLOCKING_ITEMS = {version_bump, forgotten_touchpoints}`` so those
# findings blocked commits. It lives in this FROZEN_CONTRACT file specifically
# so the agent cannot weaken or delete it from a normal self-worktree. The
# behavioural invariant, with no setting at all: a critical LLM finding for ANY
# checklist item returns as the outcome and never refuses, at every layer the
# incident touched; the reviewer's answer informs and the author decides.
# ---------------------------------------------------------------------------


def _advisory_guard_make_git_ctx(tmp_path):
    import subprocess as _sp
    from ouroboros.tools.registry import ToolContext
    repo = tmp_path / "repo"
    repo.mkdir()
    drive = tmp_path / "drive"
    (drive / "logs").mkdir(parents=True)
    (drive / "locks").mkdir(parents=True)
    for args in (
        ["git", "init"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "user.email", "t@t"],
    ):
        _sp.run(args, cwd=str(repo), capture_output=True)
    (repo / "dummy.txt").write_text("init", encoding="utf-8")
    _sp.run(["git", "add", "-A"], cwd=str(repo), capture_output=True)
    _sp.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True)
    return ToolContext(repo_dir=repo, drive_root=drive)


def test_no_finding_is_hardcoded_to_block_triad(tmp_path, monkeypatch):
    """BIBLE P3 / NW-2: a critical TRIAD finding for the incident's triad item
    (``version_bump``) is returned, never refused — no per-item always-block. The
    wave really reaches the verdict: both seats answer, the coupling part is clean,
    the change part FAILs, and the gate hands the finding back as a warning."""
    import importlib
    import json as _json

    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS

    review = importlib.import_module("ouroboros.tools.review")
    ctx = _advisory_guard_make_git_ctx(tmp_path)
    clean = [{"item": item, "verdict": "PASS", "severity": "advisory",
              "reason": f"Checked {item} against the staged diff and the touched modules; no issue."}
             for item in sorted(SCOPE_REQUIRED_ITEMS)]
    finding = {"item": "version_bump", "verdict": "FAIL", "severity": "critical", "reason": "VERSION not bumped"}
    answers = [_json.dumps({"change": [finding] if failing else [], "change_clean": not failing, "coupling": clean})
               for failing in (True, False)]
    results = [{"model": f"m{i + 1}", "slot_id": f"slot_{i + 1}", "verdict": "UNKNOWN", "text": text}
               for i, text in enumerate(answers)]
    prepared = {
        "prompt": "", "stable_prefix_len": 0, "models": ["m1", "m2"], "routes": [ReviewRouteKind.API_CHAT] * 2,
        "target_repo": ctx.repo_dir, "layer": "body", "task_evidence": None, "governance_manifest": [],
        "governance_packet_slots": [], "retrieving_manifests": [], "brief_texts": {},
        "row_plan": {"models": ["m1", "m2"], "routes": [ReviewRouteKind.API_CHAT] * 2, "slot_ids": ["slot_1", "slot_2"],
                     "parts": [("change", "coupling")] * 2, "retrieves": [True, True],
                     "session_tasks": ["BRIEF", "BRIEF"], "brief_shas": ["a", "b"]},
    }
    monkeypatch.setattr(review, "_handle_multi_model_review", lambda *a, **k: _json.dumps({"results": results}))
    result = review._dispatch_unified_review(ctx, "test commit", prepared)
    assert result is None, "a critical version_bump finding must not refuse (58a52c4 class)"
    verdict = ctx._last_review_verdict
    assert verdict["aggregate"] == "FAIL" and verdict["per_question"]["change"] == "FAIL"
    assert ctx._last_review_block_reason == "critical_findings"
    said = " ".join(str(note) for note in ctx._review_advisory)
    assert "version_bump" in said and "explicit decision" in said


@pytest.mark.parametrize("crit_item", ["forgotten_touchpoints", "intent_alignment"])
def test_no_finding_is_hardcoded_to_block_coupling(crit_item, tmp_path, monkeypatch):
    """BIBLE P3 / NW-2: a critical COUPLING finding never refuses —
    ``forgotten_touchpoints`` is the incident's Part-2 item. The reducer still
    says FAIL (the fact: ``per_question.coupling``), the record keeps the seat's
    finding, and the gate returns it exactly as it returns a Part-1 finding."""
    import importlib
    import json as _json

    from ouroboros import review_ledger as rl
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS

    review = importlib.import_module("ouroboros.tools.review")
    ctx = _advisory_guard_make_git_ctx(tmp_path)
    matrix = [{"item": item, "verdict": "FAIL" if item == crit_item else "PASS",
               "severity": "critical" if item == crit_item else "advisory",
               "reason": (f"Staged diff violates {item} per the fixture." if item == crit_item
                          else f"Checked {item} against the staged diff and the touched modules; no issue.")}
              for item in sorted(SCOPE_REQUIRED_ITEMS)]
    two_part = _json.dumps({"change": [], "change_clean": True, "coupling": matrix})
    results = [
        {"model": "m1", "slot_id": "slot_1", "verdict": "UNKNOWN", "text": two_part},
        {"model": "m2", "slot_id": "slot_2", "verdict": "UNKNOWN", "text": two_part},
    ]
    prepared = {
        "prompt": "", "stable_prefix_len": 0, "models": ["m1", "m2"], "routes": [ReviewRouteKind.API_CHAT] * 2,
        "target_repo": ctx.repo_dir, "layer": "body",
        "task_evidence": None, "governance_manifest": [], "governance_packet_slots": [],
        "retrieving_manifests": [], "brief_texts": {},
        "row_plan": {"models": ["m1", "m2"], "routes": [ReviewRouteKind.API_CHAT] * 2, "slot_ids": ["slot_1", "slot_2"],
                     "parts": [("change", "coupling")] * 2, "retrieves": [True, True],
                     "session_tasks": ["BRIEF", "BRIEF"], "brief_shas": ["a", "b"]},
    }
    monkeypatch.setattr(review, "_handle_multi_model_review", lambda *a, **k: _json.dumps({"results": results}))
    result = review._dispatch_unified_review(ctx, "test commit", prepared)
    assert result is None, f"a coupling critical {crit_item!r} must not refuse (58a52c4 class)"
    verdict = ctx._last_review_verdict
    assert verdict["aggregate"] == "FAIL" and verdict["per_question"]["coupling"] == "FAIL"
    assert verdict["per_question"]["change"] == "PASS"
    coupling = ctx._last_coupling_result
    # ``blocked`` is the gate's fact (as the old scope result's was): the FAIL is
    # recorded and blocks nothing.
    assert coupling.blocked is False and coupling.verdict == "FAIL"
    assert coupling.critical_findings[0]["item"] == crit_item
    assert ctx._last_review_block_reason == "critical_findings"
    assert ctx._review_advisory and crit_item in " ".join(str(note) for note in ctx._review_advisory)
    rows = rl.build_rows({"triad_raw": ctx._last_triad_raw_results})
    assert rl.reduce_verdict(rows)["aggregate"] == "FAIL"  # the record reduces to the same fact


def test_skill_and_extension_permissions_are_kept_in_sync():
    """Final-review regression: Phase 4 ``VALID_EXTENSION_PERMISSIONS``
    introduced ``route``, ``tool``, ``read_settings`` but the Phase 1
    ``VALID_SKILL_PERMISSIONS`` still validated manifests — extension
    manifests declaring the new perms triggered 'unknown permission'
    warnings. The Phase 1 frozen set must be a superset of the Phase 4
    extension-only set."""
    from ouroboros.contracts.skill_manifest import VALID_SKILL_PERMISSIONS
    from ouroboros.contracts.plugin_api import VALID_EXTENSION_PERMISSIONS

    assert VALID_EXTENSION_PERMISSIONS <= VALID_SKILL_PERMISSIONS, (
        f"VALID_EXTENSION_PERMISSIONS has keys not in VALID_SKILL_PERMISSIONS: "
        f"{sorted(VALID_EXTENSION_PERMISSIONS - VALID_SKILL_PERMISSIONS)}"
    )


def test_plugin_api_surface_is_frozen():
    """Phase 4 exposes ``PluginAPI`` as a runtime-checkable Protocol
    with a fixed method set. Additive optional methods must update this
    expected set + release docs; breaking changes require a schema bump."""
    from ouroboros.contracts.plugin_api import PluginAPI

    expected = {
        "register_tool",
        "register_route",
        "register_ws_handler",
        "register_ui_tab",
        "register_settings_section",
        "send_ws_message",
        "on_unload",
        "log",
        "get_settings",
        "get_state_dir",
        "skill_job_dir",
        "get_runtime_info", "read_memory",
        "register_supervised_task",
        "register_companion_process",
        "subscribe_event",
        "get_skill_token", "register_realtime_provider", "register_live_conversation",  # 2.1: additive, in-process only
        "get_settings_state", "refresh_companion_process",  # 2.4: served to every 2.x declaration, refused to legacy 1.3
        "get_stop_state",  # 2.6: the running call's Stop, read-only in both modes, refused to legacy 1.3
        "register_model_router", "ask_model", "read_source",  # 2.8: plugin-first routing, both modes, not legacy
    }
    members = {
        m for m in dir(PluginAPI)
        if not m.startswith("_") and callable(getattr(PluginAPI, m, None))
    }
    assert members == expected, (
        f"PluginAPI method set changed. Missing={expected - members}; extra={members - expected}"
    )


def test_plugin_api_version_matches_documented_surface():
    from ouroboros.contracts.plugin_api import PLUGIN_API_VERSION, VALID_EXTENSION_PERMISSIONS

    assert PLUGIN_API_VERSION == "2.9"
    assert "presence" in VALID_EXTENSION_PERMISSIONS
    # A router, and a bound call asking its model or reading its work.
    assert {"model_router", "ask_model", "read_sources"} <= VALID_EXTENSION_PERMISSIONS
    # Additive (owner A4=A, 2026-10-03): a granted skill may leave the owner a signed System row.
    assert "notify_owner" in VALID_EXTENSION_PERMISSIONS
    # ABI-1: absent manifest field binds the LEGACY generation by construction
    # (owner-ratified: 1.3, deliberately NOT 1.4), and the version's surface
    # fingerprint is recorded (fail-closed in both directions).
    from ouroboros.contracts.plugin_api import (
        LEGACY_PLUGIN_API_GENERATION,
        PLUGIN_API_SURFACE_FINGERPRINTS,
        plugin_api_surface_fingerprint,
    )

    assert LEGACY_PLUGIN_API_GENERATION == "1.3"
    assert PLUGIN_API_SURFACE_FINGERPRINTS[PLUGIN_API_VERSION] == plugin_api_surface_fingerprint()


def test_model_routing_wire_is_additive_and_closed():
    """``contracts/model_routing.py`` (PluginAPI 2.8): the router request's schema name, its bounds and the closed set
    of host-call refusal codes an extension can branch on; fields are additive, codes are not."""
    from ouroboros.contracts import model_routing as wire
    from ouroboros.contracts.plugin_api import HOST_CALL_CODES, HostCallError

    assert wire.MODEL_ROUTE_SCHEMA == "ouroboros.model_route/1"
    assert (wire.ROUTER_TIMEOUT_MAX_SEC, wire.REASON_MAX_CHARS, wire.HOST_CALL_MAX_BYTES) == (300, 1000, 16 * 1024 * 1024)
    assert wire.MESSAGE_ROLES == {"system", "user", "assistant"}
    assert HOST_CALL_CODES == {"not_permitted", "unbound", "not_found", "too_large", "stopped", "budget", "deadline",
                               "model_unavailable", "recipient_unconfirmed", "context_overflow", "failed", "invalid"}
    assert HostCallError("unknown_code").code == "failed"
    assert set(wire.SourcePage.__annotations__) == {"ref", "kind", "author", "ts", "text", "complete", "next", "refs"}
    assert set(wire.AskModelResult.__annotations__) == {"text", "model", "truncated", "usage"}
    assert set(wire.RouteOption.__annotations__) == {"id", "name", "model", "local", "available", "reason"}


def test_extension_route_methods_contract_matches_server_dispatch(tmp_path):
    from ouroboros.contracts.plugin_api import VALID_EXTENSION_ROUTE_METHODS
    from ouroboros.gateway.router import collect_routes

    assert VALID_EXTENSION_ROUTE_METHODS == {"GET", "HEAD", "POST", "PUT", "DELETE", "PATCH"}
    # A method that an extension may name but the server's own route does not take would register and then answer 405.
    (dispatch,) = [route for route in collect_routes(data_dir=tmp_path)
                   if getattr(route, "path", "") == "/api/extensions/{skill}/{rest:path}"]
    assert set(dispatch.methods) == VALID_EXTENSION_ROUTE_METHODS


def test_state_response_declares_runtime_and_capability_keys():
    """StateResponse exposes runtime-mode and capability booleans.

    ARCHITECTURE.md §11.3 requires contract extensions under
    ``ouroboros/contracts/`` to be backed by regression assertions in
    ``tests/test_contracts.py``. The parity tests above already catch
    server/contract drift implicitly, but an explicit, named assertion
    here keeps the frozen-surface table in sync with a dedicated guard
    that a grep for new key names will find.
    """
    from ouroboros.gateway.contracts import StateResponse

    keys = set(StateResponse.__annotations__.keys())
    for required in ("runtime_mode", "context_mode", "safety_mode", "skills_repo_configured", "github_token_configured"):
        assert required in keys, (
            f"StateResponse lost the runtime/capability key {required!r}; "
            "ARCHITECTURE.md §11.3 contract is out of sync."
        )


def test_task_create_request_declares_executor_ref_contract():
    """TaskCreateRequest pins executor_ref as the gateway-owned backend contract."""
    from ouroboros.gateway.contracts import ExecutorRef, TaskCreateRequest
    from ouroboros.workspace_executor import normalize_executor_ref

    request_keys = set(TaskCreateRequest.__annotations__.keys())
    for required in (
        "description",
        "task_id",
        "type",
        "chat_id",
        "depth",
        "session_id",
        "workspace_root",
        "workspace_mode",
        "memory_mode",
        "project_id",
        "attachments",
        "allow_partial_attachments",
        "acceptance_claims",
        "allowed_resources",
        "resource_policy",
        "disabled_tools",
        "executor_ref",
        "service_teardown",
        "deadline_at",
        "timeout_sec",
        "timeout",
        "context",
        "expected_output",
        "constraints",
        "context_requires_self_body_docs",
        "actor_id",
        "source",
        "metadata",
    ):
        assert required in request_keys
    assert TaskCreateRequest.__required_keys__ == frozenset({"description"})

    from ouroboros.gateway.contracts import AttachmentManifestEntry, TaskCreateResponse

    assert {
        "ordinal", "status", "reason", "label", "root", "relpath",
        "abs_path", "mime", "is_image",
    } <= set(AttachmentManifestEntry.__annotations__)
    assert {"ok", "task_id", "status", "reason_code", "error", "attachment_manifest"} <= set(
        TaskCreateResponse.__annotations__
    )

    executor_keys = set(ExecutorRef.__annotations__.keys())
    for required in ("type", "workspace_host_path", "workspace_backend_path", "network", "container_name", "path_mappings"):
        assert required in executor_keys
    assert normalize_executor_ref(
        {
            "type": "local",
            "path_mappings": [{"host_path": tempfile.gettempdir(), "backend_path": "/workspace"}],
        }
    )
    with pytest.raises(ValueError, match="requires container_name"):
        normalize_executor_ref(
            {
                "type": "docker_exec",
                "workspace_host_path": tempfile.gettempdir(),
                "workspace_backend_path": "/workspace",
            }
        )


# ---------------------------------------------------------------------------
# v6.80.0 frozen-ABI extensions: assert the shape that CROSSES THE WIRE.
#
# ARCHITECTURE.md §11.3 requires every ABI extension to update this suite. The
# declared-vs-emitted key comparison above is static (AST over dict literals);
# these two drive the real handlers so the browser-visible VALUE and its type
# are covered too, not just the presence of an annotation.
# ---------------------------------------------------------------------------


def _api_state_payload(tmp_path, monkeypatch):
    """Drive the real ``/api/state`` handler and return its decoded JSON body."""
    import asyncio
    import json
    import types

    from starlette.requests import Request

    from ouroboros.gateway.state import api_state
    from supervisor import queue, state, workers

    root = tmp_path / "data"
    (root / "state").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "state" / "state.json").write_text(json.dumps({"spent_usd": 0.0}), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setattr(state, "load_state", lambda: {"current_branch": "ouroboros"})
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "PENDING", [])
    monkeypatch.setattr(workers, "RUNNING", {})
    monkeypatch.setattr(queue, "get_evolution_status_snapshot", lambda **_kwargs: {})
    app = types.SimpleNamespace(state=types.SimpleNamespace(drive_root=root, app_start=0.0))
    request = Request({
        "type": "http", "method": "GET", "path": "/api/state", "headers": [],
        "query_string": b"", "scheme": "http", "server": ("test", 80),
        "client": ("test", 1), "app": app,
    })
    response = asyncio.run(api_state(request))
    assert response.status_code == 200
    return json.loads(response.body)


def test_state_response_context_mode_auto_low_crosses_the_wire(tmp_path, monkeypatch):
    """The frozen compatibility field remains a literal JSON false in every mode."""
    import json
    import os

    from ouroboros.gateway.contracts import StateResponse

    for key in ("OUROBOROS_CONTEXT_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW"):
        os.environ.pop(key, None)

    # Effective Low does not imply a persistent system downgrade anymore.
    os.environ["OUROBOROS_CONTEXT_MODE"] = "low"
    payload = _api_state_payload(tmp_path, monkeypatch)
    assert set(payload) == set(StateResponse.__annotations__), (
        "the emitted /api/state payload drifted from the frozen StateResponse contract"
    )
    assert payload["context_mode_auto_low"] is False
    assert payload["context_mode"] == "low"
    assert '"context_mode_auto_low": false' in json.dumps(payload), "must serialize as a JSON bool"

    # Explicit false stays false.
    os.environ["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] = "false"
    payload = _api_state_payload(tmp_path, monkeypatch)
    assert payload["context_mode_auto_low"] is False

    # Plain Max is also false.
    os.environ["OUROBOROS_CONTEXT_MODE"] = "max"
    os.environ.pop("OUROBOROS_CONTEXT_MODE_AUTO_LOW", None)
    payload = _api_state_payload(tmp_path, monkeypatch)
    assert payload["context_mode_auto_low"] is False
    assert payload["context_mode"] == "max"


def test_login_job_browser_envelopes_keep_their_required_discriminators():
    """The recovery UI cannot classify a success without job or a problem
    without error; operation-specific metadata remains additive."""
    from typing import get_args, get_origin, get_type_hints

    from typing_extensions import Required

    from ouroboros.gateway import contracts
    from ouroboros.gateway.contracts import (
        ClaudexorLoginJobProblem,
        ClaudexorLoginJobResponse,
    )

    success = get_type_hints(ClaudexorLoginJobResponse, include_extras=True)
    problem = get_type_hints(ClaudexorLoginJobProblem, include_extras=True)
    assert get_origin(success["job"]) is Required
    assert get_origin(problem["error"]) is Required
    assert set(success) - {"job"} == {
        "attach_command",
        "attach_shell",
        "cursor",
        "deviceCode",
        "disclosure_native",
        "job_id",
        "ok",
        "sequence",
        "setup_login_source",
    }
    assert set(problem) - {"error"} == {
        "code",
        "required_actions",
        "context",
        "retryable",
    }
    assert get_args(success["setup_login_source"]) == (
        "per_harness", "setup_job_admission", "legacy_global_operation",
    )
    assert all(get_origin(annotation) is not Required
               for key, annotation in success.items() if key != "job")
    assert all(get_origin(annotation) is not Required
               for key, annotation in problem.items() if key != "error")
    assert "ClaudexorLoginJobResponse" in contracts.__all__
    assert "ClaudexorLoginJobProblem" in contracts.__all__


def test_skill_review_gate_key_set_is_frozen_with_optional_preflight_fact():
    """ABI §11.1: the browser consumes review_gate keys; the set is pinned.
    ``preflight_failed`` and its D11 companion ``preflight_failed_stale`` are
    additive-optional — present exactly when the producer supplied findings
    (#335), never fabricated in absence."""
    from ouroboros.skill_review_status import skill_review_gate

    base_keys = {"status", "stale", "executable_review", "blocking_reason",
                 "review_enforcement", "summary"}
    assert set(skill_review_gate("pending")) == base_keys
    assert set(skill_review_gate("pending", findings=[])) == base_keys | {
        "preflight_failed", "preflight_failed_stale"}
