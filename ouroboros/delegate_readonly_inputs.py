"""Materialize selected or automatic native inputs for a folderless session request.

The engine accepts one readonly project scope, not additional read roots. Give
each invocation its own scratch with verified input copies (``_lineage_copies``:
bytes only, cloned where the volume can, streamed where compression may later
want the source); never pass parent scratch or external runtime data as the
engine's project. A plan-thread turn stages nothing: its thread keeps its first
folder. These copies confer no workspace/write authority. Native and session
inputs use one access owner.

``input_files`` selects ordinary files or local Git ranges. Files pass
read_file admission; delegate_git_range checks and renders the comparison. Before send or queue, each file's
exact bytes are retained in the selecting task's canonical artifact store
(``source_handles/delegated_readonly_inputs/<invocation|scheduled-<child>>/``, named by
content, ``inputs/selected/<sha256[:16]>/<name>``): the existing snapshot home that is no
deliverable, outlives the task drive, and whose name the lineage walker prunes.
A nonempty selection replaces the automatic lineage copies; a folderless start restages
it once into its scope; a start in a repository or folder
keeps it as scope and cwd and names the retained copies by absolute path:
the engine has no readable-root field, so reaching them is the harness's native read
reach, not a host guarantee. A scheduled API child's first input names its copies for
``read_file``, its parent's store being lineage; a session child's first start verifies
them. A prose path is never a selection; ``attachment_paths`` remains the separate
engine-document import. Preparation is not a read.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import pathlib
import sqlite3
import stat
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import chain
from typing import Any, Dict, List, NamedTuple, Optional

from ouroboros.delegate_git_range import FIELDS, ROOTS, STAGED_INDEX, range_span, reader_root, validated_range
from ouroboros.force_remove import force_rmtree

log = logging.getLogger(__name__)

CONTAINER = "delegated_readonly_inputs"
SELECTED_DIR = "inputs/selected"
ADDRESS_HEX = 16  # the content folder is the sha256's first 16 hex (receipts keep all 64): ~48 fewer path characters
# ``read_file``'s ordinary-file roots: ``skill_payload`` needs a bucket and skill name this selection has no field for.
INPUT_FILE_ROOTS = ("active_workspace", "system_repo", "runtime_data", "task_drive", "artifact_store",
                    "user_files", "subagent_projects", "deliverables")
INPUT_FILES_CONTRACT = (
    "Files to read, copied as they are now; if one cannot be taken, nothing starts. {path, root?}: a relative path without "
    "root is read from active_workspace. {git_range: {base, head, …}}: the patch and file list between two local commits, one of "
    f"which may be {STAGED_INDEX} for what is staged now; repository says where in root the worktree lies, path keeps it to one "
    "file or folder. A session without a folder would get this tree's files by itself; a list with an entry replaces them, [] does "
    "not. In one with a folder the copies lie outside it, so the agent must be able to read there. Sent is not read. Documents: "
    "attachment_paths.")


class InputSelectionError(ValueError):
    """A typed refusal before send, with selection or file-copy results."""

    def __init__(self, code: str, detail: str, results: Optional[List[Dict[str, Any]]] = None) -> None:
        super().__init__(detail)
        self.code, self.detail, self.results = code, detail, list(results or [])


class InputUnavailable(OSError):
    """An input cannot be staged at its exact address, or its admitted bytes are unavailable now (including a Free
    still moving or accounting, not a settled release). Refuse the start rather than treating it as a denied read."""


_RELEASED = frozenset({"artifact_released"})  # the owner let these bytes go; a Free still pending may yet keep them
_PREPARATION_ERRORS = (OSError, ValueError, subprocess.TimeoutExpired)
_START_PREPARATION_ERRORS = (*_PREPARATION_ERRORS, RuntimeError)


def _nothing_started(exc: BaseException) -> bool:
    """Distinguish the executor's marked pre-spawn ``RuntimeError`` (``execution_domain._network_none``)
    from other runtime failures. The marker describes the refused process, not previous preparation steps."""
    return isinstance(exc, RuntimeError) and getattr(exc, "process_not_started", None) is True


class ReadonlyInputs(NamedTuple):
    scope_root: str       # the folderless scope ("" when the run keeps its own root)
    instruction: str      # appended to the run's instructions
    selected: Optional[List[Dict[str, Any]]]  # the receipt: None when nothing was asked, else one row per retained file
    selection_note: str   # the selection's own text, restated in a continuation's prompt
    sources: tuple = ()   # every host path the instructions name for these inputs (``session_host_sources``)
    lineage: Optional[tuple] = None  # (count, bytes) of the automatic lineage copies this start made, else None

    @property
    def custody(self) -> Dict[str, Any]:
        """The durable source map on the start's START_REQUESTED row."""
        return {"input_files": self.selected} if self.selected is not None else {}  # an explicit [] is a fact too


NO_INPUTS = ReadonlyInputs("", "", None, "")


def input_files_parameter(scope: str) -> Dict[str, Any]:
    """The ``input_files`` schema delegate_start and schedule_subagent share. The item schema is typed
    for both: a compact custom-tool projection drops the description but keeps this structure, which
    ``selection_entries`` and ``resolve_selection`` enforce again before anything happens."""
    ordinary = {"type": "object", "required": ["path"], "additionalProperties": False, "properties": {
        "path": {"type": "string"}, "root": {"type": "string", "enum": list(INPUT_FILE_ROOTS)}}}
    git_range = {"type": "object", "required": ["base", "head"], "additionalProperties": False,
                 "properties": {**{key: {"type": "string", **({"minLength": 1} if key in {"base", "head"} else {})}
                                    for key in FIELDS},
                                "root": {"type": "string", "enum": list(ROOTS)}}}
    # The two branches are disjoint.
    items = {"anyOf": [ordinary, {"type": "object", "required": ["git_range"], "additionalProperties": False,
                                  "properties": {"git_range": git_range}}]}
    return {"input_files": {"type": "array", "items": items, "description": f"{INPUT_FILES_CONTRACT} {scope}"}}


def selection_entries(value: Any) -> Optional[List[Dict[str, Any]]]:
    """Validate the two exclusive selection shapes before either consumer proceeds."""
    if value is None:
        return None
    entries = []
    if not isinstance(value, list):
        raise InputSelectionError("input_files_invalid", "input_files must be an array")
    for item in value:
        if isinstance(item, dict) and set(item) == {"git_range"}:
            try:
                entries.append({"git_range": validated_range(item["git_range"])})
            except ValueError as exc:
                raise InputSelectionError("input_files_invalid", str(exc)) from exc
        elif isinstance(item, dict) and not set(item) - {"root", "path"}:
            path = item.get("path")
            if (not isinstance(path, str) or not path.strip() or "\x00" in path
                    or not isinstance(item.get("root", ""), str)):
                raise InputSelectionError("input_files_invalid",
                                          "input_files is a list of {root, path} objects with a nonempty path.")
            entries.append({"root": item.get("root", "").strip(), "path": path})
        else:
            raise InputSelectionError("input_files_invalid", "Select either {path, root?} or {git_range: {...}}.")
    return entries


_INERT_EMPTY = ("bucket", "skill_name")
_CHILD_METADATA_KEYS = ("resource_intent", "root_task_id", "session_id", "project_id", "allowed_resources",
                        "required_capabilities", "budget_drive_root", "child_drive_root", "workspace_root",
                        "workspace_mode", "depth_provenance")


def receiving_reader(ctx: Any, resource_policy: Any = None, *, workspace_root: str = "", child_task_id: str = "",
                     child_drive: Optional[pathlib.Path] = None, resource_intent: Optional[dict] = None,
                     task_constraint: Optional[dict] = None, workspace_mode: Optional[str] = None,
                     project_id: Optional[str] = None) -> Any:
    """The recipient's read limits ON TOP of the caller's contract (never instead of its constraint:
    every entry must pass both). A direct start's run reads in the caller's own roots.

    A scheduled child is the reader its worker will build (``agent.py``): the serving body as its system
    root, since ``body_candidate.restore`` binds no subagent while the parent's ``bind`` moved its own;
    the scheduled workspace and resource intent; and the parent's contract under the child's ``resource_policy``.
    Its project folder may differ from either body root: a source passes only where both readers name it."""
    reader = copy.copy(ctx)
    reader.task_constraint = task_constraint if task_constraint is not None else {"mode": "local_readonly_subagent"}
    if child_task_id:
        from ouroboros.artifacts import task_id_for_artifacts
        from ouroboros.body_candidate import serving_repo_dir_for
        from ouroboros.consciousness_authority import consciousness_origin_metadata
        from ouroboros.dialogue_provenance import presence_binding_authority_metadata
        from ouroboros.tool_access import canonical_data_root
        from ouroboros.tool_access_reads import capture_parent_workspace

        reader.repo_dir = reader.system_repo_dir = serving_repo_dir_for(ctx)
        reader.serving_repo_dir = None
        parent = getattr(ctx, "task_metadata", None) or {}
        parent_id = task_id_for_artifacts(ctx)
        lineage = {"parent_task_id": parent_id, "delegation_role": "subagent"}
        # Each check keeps the carrier it reads on the parent (Presence the attribute, protected artifacts a
        # nonempty metadata contract); an empty carrier takes the other's, and both take the child's policy.
        own, held = (value if isinstance(value, dict) else {}
                     for value in (getattr(ctx, "task_contract", None), parent.get("task_contract")))
        own, held = ({**contract, "lineage": {**(contract.get("lineage") or {}), **lineage},
                      **({"resource_policy": resource_policy} if resource_policy else {})}
                     for contract in (own or held, held or own))
        reader.task_contract = own
        reader.task_id, reader.is_direct_chat = child_task_id, False
        reader.project_id = project_id if project_id is not None else getattr(ctx, "project_id", "")
        reader._presence_turn, reader._presence_origin = False, None
        # The child's metadata is what dispatch gives it (supervisor/task_dispatch.py): the lineage and
        # structural keys it names, the tree origin and only the Presence binding, never the speaker's
        # event or a parent's handoff.
        reader.task_metadata = {
            **{key: copy.deepcopy(parent[key]) for key in _CHILD_METADATA_KEYS if key in parent},
            **lineage, "project_id": reader.project_id,
            **({"task_contract": held} if held else {}),
            **({"resource_intent": copy.deepcopy(resource_intent)} if resource_intent is not None else {}),
            **consciousness_origin_metadata({**parent, "task_id": parent_id}),
            **presence_binding_authority_metadata(parent, task_contract=getattr(ctx, "task_contract", None)),
            "parent_workspace": capture_parent_workspace(ctx),
        }
        if child_drive is not None:
            reader.drive_root = child_drive
            reader.task_metadata.update(drive_root=str(child_drive), child_drive_root=str(child_drive),
                                        budget_drive_root=str(canonical_data_root(ctx)))
    if workspace_root or workspace_mode is not None:
        from ouroboros.work_domain import settle

        reader.workspace_root = settle(workspace_root) if workspace_root else None
        reader.workspace_mode = "read_only" if workspace_mode is None else workspace_mode
    return reader


def require_selected_tool(ctx: Any, tool: str, args: dict) -> dict:
    """Reuse the dispatch capability checks without executing a read."""
    from ouroboros.tools.registry_core import _presence_bound_args
    from ouroboros.tools.registry_guards import _capability_resource_guard_result

    bound, refusal = _presence_bound_args(ctx, tool, args)
    if refusal:
        raise PermissionError(refusal)
    if result := _capability_resource_guard_result(ctx, tool, bound):
        raise PermissionError(result.text)
    return bound


def selected_one_line_reader(ctx: Any, ref: dict, *, page_chars: int, complete_chars: int) -> tuple:
    """Admit the named file's one-line view with the host's effective read arguments.

    An open character cursor can page through a fixed line and page size. A fixed cursor
    must permit one request for the whole source; later delivery can still shorten it.
    """
    from ouroboros.tools.core_file_tools import read_admission

    root, path = ref["root"], ref["path"]
    proposed = {"root": root, "path": path, "start_line": 1, "max_lines": 1}
    try:
        args = require_selected_tool(ctx, "read_file", proposed)
    except PermissionError:
        return None, None
    args.setdefault("max_chars", complete_chars if "start_char" in args else page_chars)
    if (args.get("root") != root or args.get("path") != path or args.keys() - (proposed.keys() | {"start_char", "max_chars"})
            or type(args["start_line"]) is not int or args["start_line"] != 1
            or type(args["max_lines"]) is not int or args["max_lines"] < 1
            or type(args["max_chars"]) is not int or args["max_chars"] < 1):
        return None, None
    if "start_char" in args and (type(args["start_char"]) is not int or args["start_char"] != 0
                                 or args["max_chars"] < complete_chars):
        return None, None
    _, binding, refusal = read_admission(ctx, root, path)
    return (args, binding) if refusal is None else (None, None)


def _dispatch_read_binding(reader: Any, args: dict, *, defer_reads=None) -> Any:
    from ouroboros.tool_access import build_resolved_resource_binding
    from ouroboros.tools.tool_resolution import _normalize_dispatch_path_args_result

    args = dict(args)
    _normalize_dispatch_path_args_result(reader, "read_file", args)
    root = args.get("root") or "active_workspace"
    if root not in INPUT_FILE_ROOTS:
        raise ValueError("input_files needs an ordinary read_file root")
    return build_resolved_resource_binding(reader, root=root, operation="read", path=args.get("path") or ".",
                                           defer_reads=defer_reads, allow_virtual=False)


def selected_read_binding(reader: Any, args: dict, *, exact: Optional[pathlib.Path] = None,
                          historic: bool = False, defer_reads=None) -> Any:
    """Resolve the reader's own dispatch spelling. Fixed args may address, never replace, the source."""
    from ouroboros.tools.registry_core import PRESENCE_RESOURCE_BLOCKED

    def operands(bound: dict) -> dict:
        # An empty skill selector is the ordinary roots' default, so a static binding of it adds nothing; every other
        # operand (a content bound, a non-empty selector, an unknown name) would change what is read and refuses.
        return {key: value for key, value in bound.items() if key not in _INERT_EMPTY or value != ""}

    if historic:
        from ouroboros.tool_access import build_resolved_resource_binding

        # Historical names stay literal on Git roots unless the grant fixes a path.
        # Other roots use normal file dispatch; every grant must still reach the same target.
        fixed = operands(require_selected_tool(reader, "read_file", {}))
        bound = {**args, **fixed}
    else:
        bound = operands(require_selected_tool(reader, "read_file", args))
    if bound.keys() - {"root", "path"} or not all(isinstance(value, str) for value in bound.values()):
        raise PermissionError(PRESENCE_RESOURCE_BLOCKED)
    if historic and "path" not in fixed and bound.get("root") in ROOTS:
        binding = build_resolved_resource_binding(reader, root=bound["root"], operation="read", path=bound["path"],
                                                  literal=True, allow_virtual=False)
    else:
        binding = _dispatch_read_binding(reader, bound, defer_reads=defer_reads)
    if exact is None and bound != args:
        exact = _dispatch_read_binding(reader, args, defer_reads=defer_reads).target_path
    if exact is not None and binding.target_path != exact:
        raise PermissionError(PRESENCE_RESOURCE_BLOCKED)
    return binding


def _admit_read(reader: Any, binding: Any, *, prospective_copy: Optional[pathlib.Path] = None,
                copy_checks=None) -> None:
    from ouroboros.tools.core_file_tools import read_admission

    # A host-issued copy receipt may supply the exact-address grant. Its byte proof belongs after both parties' policy.
    if copy_checks is not None:
        from ouroboros.presence_authority import presence_ceiling_allows_binding, presence_ceiling_from_context

        ceiling = presence_ceiling_from_context(reader)
        if (ceiling is not None and not presence_ceiling_allows_binding(ceiling, binding)
                and (expected := _prepared_copy_identity(reader, binding)) is not None):
            prospective_copy = binding.target_path
            copy_checks.append(expected)
    _, _, refusal = read_admission(reader, binding.root, str(binding.target_path), resolved_binding=binding,
                                  prospective_copy=prospective_copy)
    if refusal is not None:
        reason = str((getattr(refusal, "meta", None) or {}).get("reason_code") or "")
        if getattr(refusal, "status", "") == "unavailable" and reason not in _RELEASED:
            raise InputUnavailable(f"{binding.target_path} is unavailable now ({reason or 'unavailable'})")
        raise PermissionError(getattr(refusal, "text", refusal))


def admit_selected_source(reader: Any, binding: Any, *, entry: Optional[pathlib.Path] = None,
                          copy_checks=None) -> None:
    """Read and derive only from the proved authority coordinates; historic entries keep their lexical identity.
    Each reader answers for its own working folder beside the address it asked: a relative protected path
    anchors at both, for the caller as for the receiver, so packaging a selection into another reader's
    hands never widens the grounds a participant's own contract already set."""
    if entry is not None:
        binding = replace(binding, requested_path=entry)  # deleted directories still have historical descendants
    _admit_read(reader, binding, copy_checks=copy_checks)
    admit_selected_path_policy(reader, binding, entry=entry, read_admitted=True)


def admit_selected_path_policy(reader, binding, *, entry=None, read_admitted=False, transfer=True):
    """Check read and, when bytes are handed on, transfer, after the tool/geometry checks."""
    from ouroboros.protected_artifacts import block_reason_for_path

    operations = ("copy", "hash") if transfer else ()
    if entry is not None and transfer:
        operations += ("static_introspection",)
    targets = ((binding.target_path, False),) if entry is None else ((binding.target_path, False), (entry, True))
    policies = [binding]
    # Rebase only relative policy paths, never read grants or the historical entry: each reader's own
    # effective working folder (``active_repo_dir``'s rule, so a folderless task answers for its task
    # drive) anchors its contract's relative paths exactly as the asked address does.
    from ouroboros.tool_access import folderless_scratch_dir
    from ouroboros.tool_access_roots import RoomFolderUnavailable
    from ouroboros.tools.tool_resolution import active_repo_dir_for
    from ouroboros.work_domain import settle

    try:
        workspace = settle(folderless_scratch_dir(reader, create=False) or active_repo_dir_for(reader))
    except RoomFolderUnavailable:
        workspace = None  # The binding still supplies its own policy anchor.
    if workspace is not None and workspace != settle(binding.base_path):
        policies.append(replace(binding, base_path=workspace))
    for policy in policies:
        for target, is_entry in targets:
            needs_read = not read_admitted or is_entry or policy is not binding
            for operation in ("read_bytes", *operations) if needs_read else operations:
                if reason := block_reason_for_path(reader, target, operation, policy, entry=is_entry):
                    raise PermissionError(reason)


def _admit_copy_address(reader: Any, path: pathlib.Path) -> None:
    """Resolve the exact content address as the receiving child will read it, before publishing it."""
    try:
        binding = selected_read_binding(reader, {"path": str(path)}, exact=path)
    except (ValueError, RuntimeError) as exc:
        raise PermissionError(str(exc)) from exc  # the staging owner discards its unpublished temporary
    _admit_read(reader, binding, prospective_copy=path)


def _agreed_input_identity(*requirements: dict) -> dict:
    expected = {}
    for requirement in requirements:
        for key, value in requirement.items():
            if key in ("sha256", "size") and (value is None or value == ""):
                raise ValueError(f"empty selected input identity field: {key}")
            if expected.setdefault(key, value) != value:
                raise ValueError("conflicting selected input identities")
    return expected


def _admit_file_selection(readers: tuple, row: dict, *, scheduled: bool) -> tuple[Any, dict, tuple[str, str]]:
    """Two readers admit one physical address before integrity checks or materialization. The third value is how a
    scheduled receiver names it: its own root and the exact address its own admission accepted (``("", "")`` for a
    direct start, whose receiver reads with the caller's roots). A selector's words are the caller's: in a child's
    world the same root name can stand over another base, and an alias (a re-anchored or retry address) its own."""
    from ouroboros.tool_access import placed_source_handle_digest

    caller, reader = readers
    retained_checks, copy_checks = {}, []
    args = {key: value for key, value in row.items() if value}
    source = selected_read_binding(caller, args, defer_reads=retained_checks)
    admit_selected_source(caller, source, copy_checks=copy_checks)
    if scheduled:
        # A selector is the caller's spelling. Pin its (possibly re-anchored) original
        # address under the recipient's own root before the recipient resolves its read.
        address = source.requested_path or source.target_path
        own = reader_root(reader, source.root, address) if "root" in args else source.root
        args = {**({"root": own} if "root" in args else {}), "path": str(address)}
    received = selected_read_binding(reader, args, exact=source.target_path, defer_reads=retained_checks)
    admit_selected_source(reader, received, copy_checks=copy_checks)
    retained = retained_checks.get(source.target_path, {})
    placed = {digest for ctx, binding in ((caller, source), (reader, received))
              if (digest := placed_source_handle_digest(ctx, binding))}
    expected = _agreed_input_identity(*copy_checks, *({"sha256": digest} for digest in (*retained, *placed)))
    if copy_checks and not _verify_prepared_copy(source.target_path, copy_checks[0]):
        from ouroboros.tools.registry_core import PRESENCE_RESOURCE_BLOCKED

        raise PermissionError(PRESENCE_RESOURCE_BLOCKED)
    for verify in retained.values():
        expected = _agreed_input_identity(expected, verify())
    return source, expected, ((received.root, args["path"]) if scheduled else ("", ""))


def _prepared_copy_identity(ctx: Any, binding: Any) -> Optional[dict]:
    """Find the host-issued receipt for this exact copy without reading its contents."""

    metadata = getattr(ctx, "task_metadata", None)
    rows = metadata.get("prepared_input_files") if isinstance(metadata, dict) else None
    if str(getattr(binding, "operation", "")) != "read" or not isinstance(rows, list):
        return None
    try:
        target = pathlib.Path(binding.target_path).resolve(strict=True)
        row = next(row for row in rows if isinstance(row, dict) and row.get("status") == "prepared"
                   and row.get("local") and pathlib.Path(row["local"]).resolve(strict=True) == target)
        digest, size = row["sha256"], row["size"]
    except (StopIteration, OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None
    if type(size) is int and size >= 0 and isinstance(digest, str) and len(digest) == 64:
        return {"sha256": digest, "size": size}
    return None


def _verify_prepared_copy(target: pathlib.Path, expected: dict) -> bool:
    from ouroboros.artifacts import stream_artifact_file

    try:
        return stream_artifact_file(target, expected=expected) is not None
    except (OSError, ValueError, TypeError, RuntimeError):
        return False


def prepared_copy_read(ctx: Any, binding: Any) -> bool:
    """Only the exact, unchanged copy handed to this task needs no new Presence grant."""
    expected = _prepared_copy_identity(ctx, binding)
    return expected is not None and _verify_prepared_copy(binding.target_path, expected)


def resolve_selection(ctx: Any, entries: List[Dict[str, Any]], receiving: Any = None, *,
                      range_dir: Optional[pathlib.Path] = None) -> List[Dict[str, Any]]:
    """Admit every entry by ``read_file``'s own ``read_admission`` (Presence ceiling included) for the
    caller AND the receiving reader, before any copy."""
    readers = (ctx, receiving if receiving is not None else receiving_reader(ctx))
    resolved, results = [], []
    for index, entry in enumerate(entries):
        if "git_range" in entry:
            if range_dir is None:  # direct-start preflight validates only the selector shape
                results.append({**entry, "status": "deferred", "detail": "Git comparison happens during retention."})
                continue
            from ouroboros.delegate_git_range import RangeAdmission, materialize_range, range_binding

            admission = RangeAdmission(require_selected_tool, selected_read_binding, admit_selected_source)
            try:
                binding = range_binding(readers, entry["git_range"], admission)
                resolved.extend(materialize_range(readers, binding, entry["git_range"], range_dir / str(index),
                                                  admission))
                results.append({**entry, "status": "checked"})
            except Exception as exc:
                results.append({**entry, "status": "denied", "detail": f"{type(exc).__name__}: {exc}"})
            continue
        row = {"root": entry["root"], "path": entry["path"]}
        try:
            if row["root"] and row["root"] not in INPUT_FILE_ROOTS:
                results.append({**row, "status": "unsupported_root",
                                "detail": f"input_files reads ordinary files from {', '.join(INPUT_FILE_ROOTS)}"})
                continue
            binding, expected, (read_as, read_path) = _admit_file_selection(readers, row,
                                                                           scheduled=receiving is not None)
            row["root"] = binding.root
            target = binding.target_path
        except Exception as exc:  # an escape, policy or resolver refusal: all are denials; unavailable bytes are not
            results.append({**row, "status": "unavailable" if isinstance(exc, InputUnavailable) else "denied",
                            "detail": f"{type(exc).__name__}: {exc}"})
            continue
        try:
            contained = None if target.exists() else _contained_capture(ctx, binding, target)
            if not contained and not target.exists():
                from ouroboros.evidence_packs import materialize_path

                materialize_path(target)  # a packed checkpoint handle reads back as read_file reads it
            mode = stat.S_IFREG if contained else target.stat().st_mode
        except (OSError, ValueError) as exc:  # ValueError: a damaged container's verdict on a selected capture
            results.append({**row, "status": "missing", "source": str(target), "detail": str(exc)})
            continue
        if not stat.S_ISREG(mode):
            results.append({**row, "status": "not_a_file", "source": str(target),
                            "detail": "only regular files are copied; select each file, or bind one directory with workspace_root"})
            continue
        resolved.append({**row, "source": str(target), **({"read_as": read_as} if read_as else {}),
                         **({"read_path": read_path} if read_as and read_path != str(target) else {}),
                         **({"_expected": expected} if expected else {}),
                         **({"_contained": contained} if contained else {})})
        results.append({**row, "status": "checked", "source": str(target)})
    if any(row["status"] not in {"checked", "deferred"} for row in results):
        raise InputSelectionError("input_files_unavailable", (
            "Some selected input_files cannot be prepared, so nothing was started. Fix or drop failed entries "
            "and start again. A deferred range has not been compared."), results)
    return resolved


def copy_selection(rows: List[Dict[str, Any]], root: Optional[pathlib.Path], *, receiving: Any = None) -> List[Dict[str, Any]]:
    """Copy each checked (or already retained) row to ``root/inputs/selected/<sha256[:16]>/<name>``.

    A retained row is verified against its recorded identity; ``root=None`` verifies it in
    place (no second copy). An occupied address keeps its bytes only when they are these exact
    bytes; anything else refuses, never overwritten. A scheduled receiver must also admit the actual
    address before it is published. Any failure refuses the whole selection; a lack of room at ``root``
    (``_input_space``) leads its refusal's detail."""
    from ouroboros import task_source_store as tss
    from ouroboros import work_domain
    from ouroboros.artifact_storage import CopySpaceError, sparse_file_sink, temporary_sibling, unlink_owned_temp
    from ouroboros.artifacts import ArtifactIdentityError, copy_artifact_file, stream_artifact_file

    def identity(row: Dict[str, Any]) -> Dict[str, Any]:
        """What a row selected: a range product's immutable range included, whether copied or not."""
        return {key: row[key] for key in ("root", "path", "source", "git_range", "read_as", "read_path") if key in row}

    guard = None if root is None or not rows else _input_space(root)  # verification in place copies nothing
    receipt: List[Dict[str, Any]] = []
    for index, row in enumerate(rows):
        base = identity(row)
        name = row["path"] if "git_range" in row else pathlib.PurePath(row["source"]).name
        staging, owned = None, None
        failed = False
        try:
            recorded = {"sha256": row["sha256"], "size": row["size"]} if row.get("local") else {}
            expected = _agreed_input_identity(row.get("_expected", {}), recorded,
                                              row.get("_contained", ((), {}))[1]) or None
            if root is None:
                measured, local = stream_artifact_file(row["local"], expected=expected), pathlib.Path(row["local"])
            else:
                staging = temporary_sibling(root / SELECTED_DIR / name)
                origin = row.get("local") or row.get("_origin") or row["source"]
                contained = row.get("_contained")
                if contained or work_domain.is_work(origin):
                    with guard.destination():
                        staging.parent.mkdir(parents=True, exist_ok=True)
                    guard.check()
                    with guard.open_new(staging) as sink:
                        owned = os.fstat(sink.fileno())
                        with sparse_file_sink(sink, guard) as output:
                            if contained:
                                for chunk in tss.iter_source_chunks(*contained[0]):
                                    output.write(chunk)
                            else:
                                # A work-domain read may fill a spool on this volume before the first data write.
                                guard.remaining = 0
                                measured = work_domain.measure(origin, output)
                    if contained:
                        measured = stream_artifact_file(staging, expected=expected)
                    elif any((expected or {}).get(key) not in (None, "") and expected[key] != measured[key]
                             for key in ("sha256", "size")):
                        raise ArtifactIdentityError(f"selected input changed: {origin}", source_path=None, source_stamp=())
                else:
                    # Keep the source's mode without copying flags that can block rename or cleanup.
                    mode = stat.S_IMODE(pathlib.Path(origin).stat().st_mode)
                    measured = copy_artifact_file(origin, staging, expected=expected, mode=mode, guard=guard)
                    owned = staging.lstat()
                local = root / SELECTED_DIR / measured["sha256"][:ADDRESS_HEX] / name  # hash-stable, never positional
                if receiving is not None:
                    _admit_copy_address(receiving, local)
                with guard.destination():
                    local.parent.mkdir(parents=True, exist_ok=True)
                if local.exists() or local.is_symlink():  # a repeated selection's same bytes stay; others refuse
                    try:
                        if local.is_symlink():
                            raise OSError("a link")
                        stream_artifact_file(local, expected={"sha256": measured["sha256"], "size": measured["size"]})
                    except OSError:
                        raise OSError(f"{local} already holds other bytes; nothing was overwritten") from None
                else:
                    guard.check()
                    with guard.destination():
                        staging.replace(local)
                    owned = None
        except BaseException as exc:
            failed = True
            # A direct start reports the executor's non-start in start_inputs; a schedule needs a per-file refusal.
            refused_copy = isinstance(exc, (*_PREPARATION_ERRORS, sqlite3.Error)) or (
                receiving is not None and _nothing_started(exc))
            if isinstance(exc, work_domain.WorkDomainUnsettled) or not refused_copy:
                raise
            status = ("changed" if isinstance(exc, ArtifactIdentityError) else
                      "denied" if isinstance(exc, PermissionError) else "copy_failed")
            earlier = [{**identity(prepared), "size": prepared["size"], "sha256": prepared["sha256"],
                        "status": "not_delivered"} for prepared in receipt]
            raise InputSelectionError("input_files_unavailable", (
                f"Selected input staging stopped: {exc}. No selected input was delivered. "
                "A fresh attempt copies the selection again." if isinstance(exc, CopySpaceError) else
                "A selected input could not be prepared unchanged. No selected input was delivered."),
                [*earlier, {**base, "status": status, "detail": str(exc)}, *(
                    {**identity(later), "status": "not_attempted"} for later in rows[index + 1:])]) from exc
        finally:
            if staging is not None:
                unlink_owned_temp(staging, owned, failed=failed)
        receipt.append({**base, "status": "prepared", "local": str(local),
                        "retained": str(row.get("retained") or local), **measured})
    return receipt


_LINEAGE_COPY_ADVICE = (". This start copies eligible lineage files; a nonempty input_files "
                        "selection replaces that automatic copy with the files it names")


def _input_space(root: pathlib.Path, advice: str = "") -> Any:
    """The installation's free-space floor under this start's input copies into ``root``
    (``runtime_limits.helper_input_reserve_bytes``); a refusal names its setting, then ``advice``."""
    from ouroboros.artifact_storage import FreeSpaceFloor
    from ouroboros.runtime_limits import HELPER_INPUT_RESERVE_KEY, helper_input_reserve_bytes

    floor = helper_input_reserve_bytes()
    return FreeSpaceFloor(root, floor, (f" ({HELPER_INPUT_RESERVE_KEY})" if floor else "") + advice)


def _contained_capture(ctx: Any, binding: Any, target: Any) -> Optional[tuple]:
    """Where a selected ``delegated_runs/`` address only its task's container holds (``delegate_directory._keep``) is
    read, at ``read_file``'s logical address (a linked task folder included): ``((drive, task id, relative address),
    {sha256, size})``, the row and the identity its copy is checked against; None when the container holds none."""
    from ouroboros import task_source_views as tsv

    parsed = tsv._artifact_path_parts(tsv.logical_virtual_path(ctx, binding, target))
    if not parsed or parsed[2][:1] != ("delegated_runs",):
        return None
    where = (parsed[0], parsed[1], "/".join(parsed[2]))
    info = tsv.container_handle_info(*where)
    return (where, {"sha256": info["sha256"], "size": info["size"]}) if info else None


def schedule_selected_inputs(ctx: Any, entries: List[Dict[str, Any]], child_task_id: str,
                             resource_policy: Any = None, *, workspace_root: str = "",
                             child_drive: Optional[pathlib.Path] = None,
                             resource_intent: Optional[dict] = None,
                             project_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Check and retain a scheduled child's selection before it is queued.

    The caller's read authority AND the child's read-only limits (with its own resource
    policy) must both admit each file. The bytes stay in the scheduling task's artifact store,
    which its direct child reads as lineage. Later refusals still retain these bytes with the task."""
    folder = f"scheduled-{child_task_id}"
    reader = receiving_reader(ctx, resource_policy, workspace_root=workspace_root, child_task_id=child_task_id,
                              child_drive=child_drive, resource_intent=resource_intent, project_id=project_id)
    return _retain_selection(ctx, entries, folder, reader)


def _retain_selection(ctx, entries, folder, receiving=None):
    with ExitStack() as stack:
        staging = (pathlib.Path(stack.enter_context(tempfile.TemporaryDirectory()))
                   if any("git_range" in entry for entry in entries) else None)
        rows = resolve_selection(ctx, entries, receiving, range_dir=staging)
        root = _retained_root(ctx, folder)
        with _staging_root(root):
            receipt = copy_selection(rows, root, receiving=receiving)
            _write_manifest(root, [], receipt)
            return receipt


@contextmanager
def _staging_root(root: pathlib.Path, *, working_folder: bool = False):
    """An unfinished invocation owns only the folder it just created, never a prior selection."""
    _folder_step(root.mkdir, parents=True, exist_ok=False, own=working_folder)
    created = root.lstat()
    try:
        yield
    except BaseException:
        try:
            if created.st_ino and os.path.samestat(created, root.lstat()):
                force_rmtree(root)
                if os.path.lexists(root):
                    log.warning("Incomplete delegated input staging remains at %s", root)
        except FileNotFoundError:
            pass
        except OSError:
            log.warning("Could not remove incomplete delegated input staging at %s", root, exc_info=True)
        raise


def start_inputs(ctx: Any, authority: Any, invocation_id: str, input_files: Any, prepared: Any,
                 thread_folder: Optional[str] = None, *, actor: Optional[Dict[str, Any]] = None, scope_paths: Any = None):
    """Validate scope and selection before staging and recording the request.
    Omission/[] never gates a writer; plan turns keep ``thread_folder`` (``prepare_readonly_inputs``).
    Failures distinguish folder (``_folder_step``) and input preparation."""
    from ouroboros.delegate_directory import folderless_scope_refusal
    from ouroboros.delegate_evidence import record_start_blocked
    from ouroboros.delegate_shared import _fail
    from ouroboros.work_domain import WorkDomainUnsettled

    def refuse(code: str, detail: str, **facts):
        record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), code)
        return NO_INPUTS, _fail("delegate_start", code, detail, definitely_unrun=True, engine_discovery_completed=True,
                                **({} if facts.get("workspace_unprepared") else {"inputs_unprepared": True}), **facts)

    try:
        entries = selection_entries(input_files)
        asked = entries is not None or bool(prepared)
        if not (authority.access == "readonly" or authority.investigation):
            if entries or (entries is None and prepared):
                return refuse("input_files_readonly_only", "input_files prepares inputs for a read-only run; "
                              "this start can write. Omit input_files, or start it read-only.")
            return NO_INPUTS._replace(selected=[] if asked else None), None
        if authority.investigation and thread_folder is None and (blocked := folderless_scope_refusal(ctx, scope_paths)):
            return NO_INPUTS, blocked
        actor = actor or {}
        bootstrap = getattr(ctx, "_configured_actor_bootstrap", None) or {}
        inputs = prepare_readonly_inputs(ctx, invocation_id, entries, prepared, thread_folder=thread_folder,
                                         **({"first_order": True} if actor.get("first_work_order_start") else {}))
        if authority.investigation and inputs.scope_root and not inputs.selected and _narrowed(scope_paths):
            inputs = inputs._replace(instruction=SCOPED_OUT, selection_note=SCOPED_OUT)
        if actor.get("compiled_work_order") and entries is not None and bootstrap.get("prepared_input_files"):
            note = ("\nThis start's explicit input_files replaces the original schedule-time selection. "
                    + ("Use the selected copies above." if entries else "The effective explicit selection is empty ([])."))
            inputs = inputs._replace(instruction=inputs.instruction + note, selection_note=inputs.selection_note + note)
    except _START_PREPARATION_ERRORS as exc:
        not_started = _nothing_started(exc)
        if isinstance(exc, RuntimeError) and not not_started:
            raise
        detail = str(exc)
        if manifest := getattr(exc, "retained_inputs_manifest", None):
            detail += f" Open the retained selection's map with read_file(path={json.dumps(str(manifest))})."
        if isinstance(exc, InputSelectionError):
            return refuse(exc.code, detail, input_files=exc.results)
        facts = {"workspace_unprepared": True} if getattr(exc, "workspace_unprepared", False) else {}
        # No model start was sent; this does not settle the process that was preparing its inputs.
        if isinstance(exc, WorkDomainUnsettled):
            facts["cause"] = "work_domain_unsettled"
        elif not_started:
            facts["cause"] = "work_domain_not_started"
        return refuse("readonly_inputs_unavailable", detail, **facts)
    return inputs._replace(selected=inputs.selected if asked else None), None


SCOPED_OUT = ("\nREADONLY INPUTS: this scope may omit automatic lineage copies or inputs.json. "
              "Check the run's working folder for what was carried.\n")


def _narrowed(scope_paths: Any) -> bool:
    """Whether ``scope_paths`` name part of a copy, not the whole folder (``.``, as the engine reads each path)."""
    from ouroboros.delegate_directory import engine_scope_path

    return isinstance(scope_paths, (list, tuple)) and bool(scope_paths) and "." not in {
        engine_scope_path(str(path)) for path in scope_paths}


def replayed_lineage(request: Any, invocation_id: str, investigation: bool, selected: Any) -> Optional[str]:
    """What a replayed start may say of automatic lineage copies it holds no count of, from what THAT start's own
    request recorded and nothing else (no folder is read or made before the engine's lookup): ``NO_RECORD`` only
    where it was prepared for them (a read-only or investigation start without a nonempty selection whose recorded
    ``scope.root`` is this invocation's own local preparation address, ``<task drive>/CONTAINER/<invocation_id>``),
    else None: a managed copy's address is kept by its scratch owner, so the record alone does not decide it."""
    from ouroboros.helper_receipt import NO_RECORD

    body = request if isinstance(request, dict) else {}
    root = pathlib.PurePath(str((body.get("scope") if isinstance(body.get("scope"), dict) else {}).get("root") or ""))
    prepared = bool(invocation_id) and root.name == invocation_id and root.parent.name == CONTAINER
    possible = (body.get("access") == "readonly" or investigation) and not selected and prepared
    return NO_RECORD if possible else None


def prepare_readonly_inputs(ctx: Any, invocation_id: str, entries: Optional[List[Dict[str, Any]]] = None,
                            prepared: Optional[List[Dict[str, Any]]] = None, *,
                            thread_folder: Optional[str] = None, first_order: bool = False) -> ReadonlyInputs:
    """This invocation's inputs: the explicit selection, which replaces folderless lineage copies, else those copies.

    ``entries`` are this call's ``input_files``; ``prepared`` a scheduled child's
    schedule-time receipt for its first start; either one, nonempty, is the whole set (no lineage
    file is enumerated or copied). Without either, the scheduled attachment selector can still narrow
    automatic attachment copies. A plan-thread turn (``thread_folder`` given) runs in the folder
    its thread was created on, whose copies that start staged: the engine drops a turn's scope and
    no other field reaches a new folder, so the turn stages nothing, keeps that folder (as the
    engine's thread record names it) as its scope and registration identity, and names its
    selection by retained path, outside it. A folderless turn whose record names no folder ("")
    is refused before anything is retained, staged or registered: no other root stands in for it."""
    from ouroboros.tool_access import folderless_scratch_dir

    if entries is not None:
        prepared = None  # an explicit [] replaces the schedule-time selection too
    turn = thread_folder is not None  # a turn works in its thread's folder: what it makes here only stages inputs
    scratch = _folder_step(folderless_scratch_dir, ctx, own=not turn)
    if scratch is None and not (entries or prepared):
        return ReadonlyInputs("", "", [], "")
    if not invocation_id or pathlib.Path(invocation_id).name != invocation_id:
        raise ValueError("invalid readonly invocation identity")
    container = None if scratch is None else _folder_step(_owned_container, scratch, own=not turn)
    if container is not None and thread_folder == "":
        raise ValueError("The engine's record of this plan thread names no folder (repoRoot), so this read-only "
                         "turn's scope is unknown; nothing was retained, staged, registered or sent. Start a "
                         "fresh plan, or continue once the engine names the thread's folder.")
    rows = _retain_selection(ctx, entries, invocation_id) if entries else list(prepared or [])
    try:
        if container is None or turn:  # the run keeps its folder and names the retained copies
            scope = (thread_folder or "") if container is not None else ""
            outside = [{**row, "carrier": "outside_scope_path"} for row in (rows if entries else copy_selection(rows, None))]
            if not outside:
                return ReadonlyInputs(scope, "\n" if container is None else "", [], "")
            manifest = retained_input_map(outside[0])
            beside = thread_folder or getattr(ctx, "workspace_root", "") or manifest.parent
            if (delivered := _work_delivery(ctx, invocation_id, None, outside, beside)) is not None:
                outside = [{**row, "local": str(delivered / _selected_rel(row))} for row in outside]
                manifest = delivered / "inputs.json"
            named = tuple(dict.fromkeys([*(row["local"] for row in outside), str(manifest)]))
            note = _selection_note(manifest, outside, inside_scope=False)
            return ReadonlyInputs(scope, "\n" + note, outside, note, named)
        root = container / invocation_id
        with _staging_root(root, working_folder=True):
            lineage = [] if rows else _lineage_copies(ctx, root, **({"first_order": True} if first_order else {}))
            receipt = [{**row, "carrier": "scope"} for row in copy_selection(rows, root)]
            _write_manifest(root, lineage, receipt)
            if (delivered := _work_delivery(ctx, invocation_id, root, receipt, root)) is not None:
                receipt = [{**row, "local": str(delivered / pathlib.Path(row["local"]).relative_to(root))} for row in receipt]
                root = delivered
    except _START_PREPARATION_ERRORS as exc:
        # This copy's failure never invalidates the earlier selection's address.
        if rows and rows[0].get("retained") and (isinstance(exc, _PREPARATION_ERRORS) or _nothing_started(exc)):
            exc.retained_inputs_manifest = retained_input_map(rows[0])
        raise
    note = _selection_note(root / "inputs.json", receipt, inside_scope=True, scope=root) if receipt else ""
    return ReadonlyInputs(str(root), (
        "\nREADONLY INPUTS: This invocation has its own scratch scope, not a workspace grant. "
        "inputs.json maps the selected files, or default native lineage sources, to verified local copies. "
        "Read those local paths when the work order names the original sources. "
        "The manifest describes staged copies, not an additional filesystem-read boundary.\n"
    ) + note, receipt, note, (str(root),),
        (len(lineage), sum(int(row["size"]) for row in lineage)) if lineage else None)


def _selected_rel(row: Dict[str, Any]) -> str:
    return f"{SELECTED_DIR}/{row['sha256'][:ADDRESS_HEX]}/{pathlib.Path(row['local']).name}"


def _work_delivery(ctx: Any, invocation_id: str, root: Optional[pathlib.Path], rows: List[Dict[str, Any]],
                   execution: Any) -> Optional[pathlib.Path]:
    """Managed (``work_domain``): this invocation's inputs materialized in the work domain, so the work engine reads
    their bytes there and nothing of the service. The folder is a session scratch its task's drive owns
    (``session_scratch_owners/inputs-<invocation>``, made by ``workspace_preflight._session_scratch`` apart from
    ``execution``): the scratch release retires it once that task is over, or its drive's settlement does, a producer's retention
    marker or an unlistable subtree holding it as any scratch's, and a plan-thread turn keeps naming it meanwhile.
    ``root``: the folderless scope the service staged, mirrored whole (``inputs.json`` included), whose folder made
    here is the run's own (``_folder_step``); else the selected rows' verified copies under ``inputs/selected`` with
    their own ``inputs.json``, beside a folder the run already has. One tar stream the container unpacks as the work
    domain. None unmanaged: the service's own copies stay what the run reads."""
    from ouroboros import work_domain

    if not work_domain.managed():
        return None
    from ouroboros.task_results import validate_task_id
    from ouroboros.tool_access_paths import canonical_data_root
    from ouroboros.workspace_preflight import (
        SESSION_SCRATCH_DIRNAME,
        _note_open_scratch,
        _owned_directory,
        _session_scratch,
    )

    task_id, key, execution = validate_task_id(str(getattr(ctx, "task_id", "") or "")), f"inputs-{invocation_id}", \
        work_domain.settle(execution)
    owner = _folder_step(_owned_directory, getattr(ctx, "drive_root", ""),
                         ("task_drives", task_id, SESSION_SCRATCH_DIRNAME, key), execution, own=root is not None)
    target = _folder_step(_session_scratch, owner, execution, own=root is not None)
    _note_open_scratch(canonical_data_root(ctx), task_id, key, owner)
    members = []
    if root is not None:
        for folder, _dirs, files in os.walk(root, followlinks=False, onerror=_raise_walk_error):
            for name in sorted(files):
                path = pathlib.Path(folder) / name
                if not path.is_symlink():
                    members.append((path.relative_to(root).as_posix(), path,
                                    stat.S_IMODE(path.stat().st_mode)))
    else:
        selected = []
        for row in rows:
            rel = _selected_rel(row)
            members.append((rel, pathlib.Path(row["local"]), 0o644))  # the service's own verified copy
            selected.append(_manifest_row(row, rel))
        members.append(("inputs.json", json.dumps(selected, ensure_ascii=False, indent=2).encode("utf-8"), 0o644))
    work_domain.import_tree(target, members)
    return target


def _manifest_row(row, local):
    return {**{key: row[key] for key in ("root", "read_as", "read_path", "source", "git_range", "sha256", "size")
               if key in row},
            "local": local, "selected_path": row["path"], "source_sha256": row["sha256"], "source_size": row["size"]}


def retained_input_map(row: Dict[str, Any]) -> pathlib.Path:
    """The manifest beside a retained selection, not a run's scratch copy."""
    return pathlib.Path(row["retained"]).parents[3] / "inputs.json"


def _write_manifest(root: pathlib.Path, lineage: List[Dict[str, Any]], receipt: List[Dict[str, Any]]) -> None:
    from ouroboros.utils import write_bytes_atomic

    selected = [_manifest_row(row, pathlib.Path(row["local"]).relative_to(root).as_posix()) for row in receipt]
    write_bytes_atomic(root / "inputs.json", json.dumps(lineage + selected, ensure_ascii=False, indent=2).encode("utf-8"))


def selection_label(row):
    """A selection as its receiver reads it: a scheduled child's own root and the exact address its own admission
    accepted (the source, unless that address was an alias of it), with the parent's words beside it where they differ
    (what the parent called it: a link's name, its own root name, a relative path); a direct start's or an older
    record's own words."""
    if spec := row.get("git_range"):
        return (f"{row.get('read_as') or row['root']}:{row['source']} {range_span(spec)} "
                f"{json.dumps(spec['path'])} -> {row['path']}")
    selected = f"{row['root']}:{row['path']}"
    if not row.get("read_as"):
        return selected
    shown = f"{row['read_as']}:{row.get('read_path') or row['source']}"
    return shown if shown == selected else f"{shown} (selected as {selected})"


def _selection_rows(rows: List[Dict[str, Any]], scope: Optional[pathlib.Path] = None) -> str:
    def inside(row: Dict[str, Any]) -> str:
        return f"{pathlib.Path(row['local']).relative_to(scope).as_posix()} in this folder, host path " if scope else ""

    rendered = "\n".join(f"- {selection_label(row)} -> {inside(row)}{row['local']} "
                         f"(sha256 {row['sha256']}, {row['size']} bytes)" for row in rows)
    if any(row.get("git_range") for row in rows):
        rendered += ("\nFor each range, range.json gives the original range.patch hash and names the "
                     "lossless text companion and its inverse, if needed. For UTF-8-only readers use the companion when listed. "
                     "With read_file, follow the returned start_char if cut within a window, or advance start_line past a complete page.")
    return rendered


def _selection_note(manifest: Any, receipt: List[Dict[str, Any]], *, inside_scope: bool,
                    scope: Optional[pathlib.Path] = None) -> str:
    where = ("inside this run's folder" if inside_scope else
             "outside this run's folder, which this selection does not change; the host prepared them but cannot "
             "confirm this harness may read outside its folder; report an unreadable copy rather than guess its contents")
    return (f"SELECTED INPUT FILES: this start uses the following copies; the host retained their exact bytes before this "
            f"run started, {where}. Manifest: {manifest}. Preparation is not a read: open the copies "
            f"you need.\n{_selection_rows(receipt, scope)}\n")


def native_selection_block(rows: Any) -> str:
    """A scheduled child's own reference to its retained copies, frozen into its first input; "" without any."""
    if not rows:
        return ""
    return ("[SELECTED INPUT FILES]\nThe parent selected these files (input_files); the host retained each one's exact "
            "bytes before queueing this task, so a copy still holds what was selected even if the original changed. Read "
            "a copy with read_file(path=<its absolute path below>); read_file reads UTF-8 text and reports a binary file "
            "as an error. Preparation is not a read.\n" + _selection_rows(rows))


def _retained_root(ctx: Any, folder: str) -> pathlib.Path:
    """This task's canonical retained home for one selection (``review_source_closure``'s snapshot pattern)."""
    from ouroboros.artifacts import task_artifact_dir_path, task_id_for_artifacts
    from ouroboros.tool_access import canonical_data_root

    return (task_artifact_dir_path(canonical_data_root(ctx), task_id_for_artifacts(ctx), create=True)
            / "source_handles" / CONTAINER / folder)


def _folder_step(make: Any, *args: Any, own: bool = True, **kwargs: Any) -> Any:
    """One step making the folder a read-only run works in (a folderless run's task scratch, the owned container and
    the invocation's folder; a managed run's work-domain folder, ``_work_delivery``): its failure says that folder was
    not prepared (``workspace_unprepared``, which ``start_inputs`` carries), a cause apart from its inputs' and their
    copies'. ``own`` false: the run already has its folder (a plan-thread turn's, kept by its thread; a task's own
    workspace), so the same step only stages its inputs and its failure stays theirs."""
    try:
        return make(*args, **kwargs)
    except _START_PREPARATION_ERRORS as exc:
        if own and (isinstance(exc, _PREPARATION_ERRORS) or _nothing_started(exc)):
            exc.workspace_unprepared = True
        raise


def _owned_container(base: pathlib.Path) -> pathlib.Path:
    container = pathlib.Path(base) / CONTAINER
    if container.is_symlink() or container.resolve(strict=False).parent != pathlib.Path(base).resolve():
        raise ValueError("readonly scratch container is not owned by this task")
    return container


def _late_attachment_paths(ctx, base, data) -> dict:
    """Name later addressed files in a readable parent/root's store, not that store's attachment directory."""
    from ouroboros.chat_chain import _FULL_DIGEST
    from ouroboros.headless import ARTIFACTS_DIR
    from ouroboros.owner_held_state import ATTACHMENT_SELECTION_UPPER
    from ouroboros.owner_mailbox import later_addressed_attachments
    from ouroboros.store import StoreError

    metadata = getattr(ctx, "task_metadata", None) or {}
    task_id = base.name
    if (base.parts[-3:-1] != ARTIFACTS_DIR.parts
            or task_id not in (metadata.get("parent_task_id"), metadata.get("root_task_id"))):
        return {}
    lower = metadata.get(ATTACHMENT_SELECTION_UPPER)
    if type(lower) is not int or lower < 0 or (base / "attachments").is_symlink():
        return {}
    paths = {}
    try:
        for row in later_addressed_attachments(base.parents[2], task_id, data, lower):
            relpath = str(row.get("relpath") or "")
            rel = pathlib.PurePosixPath(relpath)
            if (row.get("status") != "staged" or row.get("root") != "artifact_store" or rel.as_posix() != relpath
                    or len(rel.parts) != 2 or rel.parts[0] != "attachments" or rel.name == ".." or "\\" in relpath):
                continue
            size, digest = row.get("size"), row.get("sha256")
            if type(size) is not int or size < 0 or not _FULL_DIGEST.fullmatch(str(digest or "")):
                continue
            expected = {"size": size, "sha256": digest}
            if paths.setdefault(base.joinpath(*rel.parts), expected) != expected:
                raise InputUnavailable(f"addressed attachment {relpath} has conflicting captured identities")
    except StoreError as exc:
        raise InputUnavailable(f"the addressed attachments of {task_id} could not be verified: {exc}") from exc
    return paths


def _lineage_copies(ctx: Any, root: pathlib.Path, *, first_order: bool = False) -> List[Dict[str, Any]]:
    """Verified bytes on a separate inode, with ROOT's new-file mode, not the source's mode or times. A clone is
    atomic; a bounded stream refuses a changing source (``artifacts.copy_artifact_file``). Reserved task-relative
    container paths and files held only inside them (run captures) are never copied in any mode: use ``read_file``
    or an explicit selection. An uncompressed record ``record_compression.in_scope`` names always streams: APFS
    clones otherwise keep the source shared while they live (permanently before macOS 14). Cloning an already
    compressed record keeps its compression."""
    from ouroboros.artifact_storage import compression_supported, is_compressed
    from ouroboros.artifacts import copy_artifact_file
    from ouroboros.delegate_documents import task_contract
    from ouroboros.record_compression import in_scope
    from ouroboros.task_source_store import drive_task_address, is_reserved_container_rel_path
    from ouroboros.tool_access import (
        active_tool_profile,
        build_resolved_resource_binding,
        canonical_data_root,
        decide_tool_access,
        lineage_read_roots,
    )
    from ouroboros.tool_access_reads import scheduled_origin

    reader = receiving_reader(ctx)
    contract = task_contract(ctx)
    limited_attachments = "inherited_attachment_paths" in contract
    include_later = first_order and limited_attachments and contract.get("input_sources") != "declared"
    own_task_id = str(getattr(ctx, "task_id", "") or "")
    manifest, data = [], canonical_data_root(ctx)
    preserve_compression = compression_supported()
    mode = stat.S_IMODE(root.stat().st_mode) & 0o666  # ROOT is this start's new folder: what a new file gets here
    guard = None
    try:
        try:  # read once for this crawl (``lineage_read_roots`` asks it again): an unread receipt is no absent origin
            scheduled_origin(ctx, strict=True)
        except Exception as exc:
            raise InputUnavailable(f"the schedule receipt naming this task's origin cannot be read now ({exc}), so "
                                   "which origin's files belong here is unknown") from exc
        for label in ("task_drive", "artifact_store"):
            if not decide_tool_access(profile=active_tool_profile(reader), root=label, operation="read").allow:
                continue
            for index, base in enumerate(lineage_read_roots(ctx, label)):
                try:
                    if not stat.S_ISDIR(base.stat().st_mode):
                        raise OSError(f"lineage input container is not a directory: {base}")
                except FileNotFoundError:
                    continue
                excluded = limited_attachments and (label == "task_drive" or base.name != own_task_id)
                if label == "artifact_store":
                    _moved_slots(reader, base, skip_attachments=excluded)
                seen = set()
                sources = _input_files(base, drive=label == "task_drive") if excluded else _input_files(base)
                late = _late_attachment_paths(ctx, base, data) if include_later and excluded and label == "artifact_store" else {}
                for source in chain(sources, late):
                    relative = source.relative_to(base)
                    seen.add(relative.as_posix())
                    if source.is_symlink() or is_reserved_container_rel_path(  # a task container's own files
                            relative if label == "artifact_store" else drive_task_address(relative)):
                        continue
                    binding = build_resolved_resource_binding(reader, root=label, operation="read", path=str(source),
                                                              allow_virtual=False)
                    if (label == "task_drive" or source in late) and binding.target_path != source:
                        raise InputUnavailable(f"a {label} lineage entry cannot be addressed exactly")
                    try:
                        admit_selected_source(reader, binding)
                    except PermissionError:  # a denial or the owner's release; unavailable bytes refuse the start
                        continue
                    info = os.lstat(binding.target_path)  # one stat: its type here, its compression below
                    if label == "task_drive" and stat.S_ISSOCK(info.st_mode):
                        continue  # a tool's live socket in the drive holds no bytes to copy (#4701)
                    if not stat.S_ISREG(info.st_mode):  # a FIFO, a device: refused before any copy opens it
                        raise InputUnavailable(f"{binding.target_path} is not a regular file")
                    local = pathlib.Path("inputs") / label / str(index) / relative
                    clone = not preserve_compression or not in_scope(data, binding.target_path) or is_compressed(info)
                    expected = {"expected": late[source]} if source in late else {}
                    if guard is None:
                        guard = _input_space(root, _LINEAGE_COPY_ADVICE)
                    measured = copy_artifact_file(binding.target_path, root / local, mode=mode, clone=clone,
                                                  guard=guard, **expected)  # fenced, verified, kept above the floor
                    manifest.append({"root": label, "source": str(source), "local": local.as_posix(),
                                     "source_sha256": measured["sha256"], "source_size": measured["size"],
                                     "sha256": measured["sha256"], "size": measured["size"]})
                if label == "artifact_store":
                    _moved_slots(reader, base, seen, skip_attachments=excluded)  # recheck Free after the crawl
    except InputUnavailable as exc:
        raise InputUnavailable(f"{exc}{_LINEAGE_COPY_ADVICE}") from exc
    return manifest


def _moved_slots(reader: Any, base: pathlib.Path, seen: Optional[set] = None, *, skip_attachments: bool = False) -> None:
    """Before ``base``'s crawl (one task's file store), and again after it with the paths it ``seen``: each address
    its release record holds with no settled receipt (a Free still moving or accounted uncertain,
    ``PublicationReleases``) that no entry names now, or that the crawl never met, as ``release`` moves a slot after
    recording it and before its accounting, takes a present file's admission. A denial or settled release leaves it
    out; anything else, an unreadable record included, refuses the start (``InputUnavailable``)."""
    from ouroboros import payload_release_state as release_state
    from ouroboros.tool_access import build_resolved_resource_binding

    position = release_state._store_position(base)
    if position is None or position[2]:
        return
    try:
        state = release_state.read_release_state(*position[:2])
    except Exception as exc:  # as ``require_file_available`` reads it: any failure is ``artifact_unavailable``
        raise InputUnavailable(f"{base}'s release record cannot be read now ({exc})") from exc
    for rel in sorted({*state.pending, *state.uncertain} - set(state.released)):
        parts, path = rel.split("/"), base / rel
        if ((skip_attachments and parts[0] == "attachments")
                or CONTAINER in parts or (os.path.lexists(path) if seen is None else rel in seen)
                or any(base.joinpath(*parts[:depth]).is_symlink() for depth in range(1, len(parts)))):
            continue  # what the crawl reads or skips anyway
        try:
            admit_selected_source(reader, build_resolved_resource_binding(reader, root="artifact_store",
                                                                          operation="read", path=str(path)))
        except PermissionError:
            continue
        raise InputUnavailable(f"{path} is addressed by a Free not settled, and no entry the crawl met holds it")


def _raise_walk_error(exc):
    raise exc


def _input_files(base, *, drive: Optional[bool] = None):
    for folder, dirs, files in os.walk(base, followlinks=False, onerror=_raise_walk_error):
        if drive is not None and "attachments" in dirs:
            relative = pathlib.Path(folder).relative_to(base).parts
            if (drive is False and not relative) or (
                    drive is True and len(relative) == 3 and relative[:2] == ("task_results", "artifacts")):
                dirs.remove("attachments")
        dirs[:] = sorted(name for name in dirs if name != CONTAINER and not pathlib.Path(folder, name).is_symlink())
        yield from (pathlib.Path(folder, name) for name in sorted(files))
