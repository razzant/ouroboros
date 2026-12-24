"""Where a file tool may write, the peer state exclusion it shares with readers, and restricted action identity.

``write_block_reason`` is the one rule every writing tool asks about a resolved
target. File readers do not use credential shapes or helper-only exclusions; with
the writers they share Files' peer state exclusion (``peer_state_refusal``). The
runtime target predicates below serve the existing shell-control policy;
the profile predicate also serves browser actions and origin delegation.
"""

from __future__ import annotations

import contextlib
import pathlib
import posixpath
import stat
from typing import TYPE_CHECKING, Any, Callable, Iterable

from ouroboros.contracts.skill_payload_policy import (
    SKILL_OWNER_STATE_FILENAMES as _SKILL_OWNER_STATE_FILENAMES,
    SKILL_PAYLOAD_ALL_BUCKETS,
    SKILL_PAYLOAD_BUCKETS,
    SKILL_PAYLOAD_CONTROL_DIRNAMES,
    SKILL_PAYLOAD_CONTROL_FILENAMES,
    is_skill_control_plane_path,
    is_skill_create_typo,
    is_skill_owner_state_alias,
    is_skill_owner_state_target as _is_skill_owner_state_target,
)
from ouroboros.credential_shapes import RUNTIME_SECRET_FILE_NAMES

if TYPE_CHECKING:  # pragma: no cover
    from ouroboros.tools.registry import ToolContext


def is_restricted_subagent_profile(ctx: ToolContext) -> bool:
    """Identity for restricted actions, independent from inherited file reads."""
    from ouroboros.tool_access import active_tool_profile
    profile = active_tool_profile(ctx)
    if profile == "acting_subagent":
        try:
            from ouroboros.config import get_runtime_mode
            from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

            if mode_has_unrestricted_agency(get_runtime_mode()):
                return False
        except Exception:
            pass
    return profile in ("local_readonly_subagent", "acting_subagent")


def _is_runtime_secret_data_path(norm: str, *, include_owner_state: bool = True,
                                 data_root: pathlib.Path | None = None) -> bool:
    text = str(norm or "").replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    if not text:
        return False
    parts = [part.lower() for part in text.split("/") if part and part != "."]
    if not parts:
        return False
    # These are stores at the runtime root, not directory-name patterns in
    # task payloads, source trees or artifact stores beneath it.
    if parts[0] in {"auth", "credentials", "secrets", "tokens"} or (
        ".." not in parts and parts[:2] == ["state", "sign_in"]
    ):
        return True
    clean = posixpath.normpath("/".join(parts)).split("/")
    if clean[:2] == ["state", "remote_engines"] and (len(clean) == 2 or clean[2] != "_facts"):
        return True
    if data_root is not None:  # peer link and Windows hosting state, by name or identity on the root it lies in
        from ouroboros.peer_link_store import is_secret_file

        if is_secret_file(pathlib.Path(data_root) / text, data_root):
            return True
    name = parts[-1]
    normalized_names = {name, name.lstrip(".")}
    if name.lstrip(".") == "settings.tmp":
        normalized_names.add("settings.json")
    protected_names = RUNTIME_SECRET_FILE_NAMES | (_SKILL_OWNER_STATE_FILENAMES if include_owner_state else set())
    for protected_name in protected_names:
        bare = name.lstrip(".")
        if bare.startswith(f"{protected_name}.tmp") or bare.startswith(f"{protected_name}.lock"):
            normalized_names.add(protected_name)
    if normalized_names & protected_names:
        return True
    if name.startswith(".env") or name.endswith(".env") or ".env." in name:
        return True
    return False


def _is_runtime_secret_repo_path(norm: str, *, credential_names: bool = True) -> bool:
    """Repo source names do not confer owner authority or identify a secret store."""
    text = str(norm or "").replace("\\", "/").strip()
    parts = pathlib.PurePosixPath(text).parts
    if ".git" in {part.lower() for part in parts}:
        return True
    if not credential_names:
        return False
    # A project filename alone does not identify an owner credential store.
    # Match the live dotenv forms, not an ordinary example/template payload.
    name = pathlib.PurePosixPath(text).name.lower()
    if name.startswith(".env") or name.endswith(".env") or ".env." in name:
        return not name.endswith((".example", ".sample", ".template", ".dist"))
    return False


def runtime_data_roots(ctx: ToolContext) -> list[pathlib.Path]:
    """All runtime roots used by file admission, including a forked child's parent.

    The root set comes from the existing vision/file parity owner: child drive,
    canonical budget drive, and configured runtime admission root. A child's
    isolated drive must not hide canonical owner state nested in its repository.
    """
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.config import DATA_DIR

    values = [getattr(ctx, "drive_root", "")]
    try:
        values.append(canonical_data_root(ctx))
    except Exception:
        pass
    values.append(DATA_DIR)
    roots = []
    for value in values:
        if not str(value or "").strip():
            continue
        try:
            root = pathlib.Path(value).expanduser().resolve(strict=False)
        except (OSError, ValueError, RuntimeError):
            continue
        if root not in roots:
            roots.append(root)
    return roots


def scoped_runtime_read_refusal(ctx: ToolContext, target: pathlib.Path, roots: list[pathlib.Path]) -> str:
    """The original source keeps its reader policy under any generic file root."""
    from ouroboros.tools.project_journal import journal_resource_read_refusal
    from ouroboros.tools.recent_tasks import retained_focus_path_refusal

    return (journal_resource_read_refusal(ctx, target, data_roots=roots)
            or retained_focus_path_refusal(ctx, target, data_roots=roots))


_PEER_STATE_WRITE_REASON = (
    "peer link and Windows hosting state is owner/runtime control-plane state, "
    "changed through Circles and Settings → Host computer, not by generic data tools."
)


def peer_state_refusal(ctx: ToolContext, roots: list[pathlib.Path] | None = None, *,
                       write: bool = False) -> Callable[..., str]:
    """Prepare, once per file tool call, the peer state exclusion Files has (``peer_link_store.is_secret_file``).

    ``check(*paths, root=None)`` judges each spelling it is given (and ``is_secret_file`` its resolution) on ``root``
    or on every runtime root (``roots``, else ``runtime_data_roots``) and answers the read or the write refusal, or
    "". Below Cyber Pro generic file tools never read, list, search, write, edit or append to peer state; Cyber Pro
    keeps the exemption the skill owner-state and ``settings.json`` guards have (for a write: in the running work's mode). Only a candidate is judged whole: what
    ``may_be_secret_file`` names (a peer state name or folder, a link) or a file with a second hard link (the
    registry, the bindings record or the hosting state under another name), so a walk pays a name check per entry.
    """
    from ouroboros.config import get_runtime_mode
    from ouroboros.consciousness_authority import task_runtime_mode
    from ouroboros.peer_link_store import is_secret_file, may_be_secret_file
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    exempt = mode_has_unrestricted_agency(task_runtime_mode(ctx) if write else get_runtime_mode())
    roots = [] if exempt else runtime_data_roots(ctx) if roots is None else roots
    refusal = (f"⚠️ DATA_WRITE_BLOCKED: {_PEER_STATE_WRITE_REASON}" if write else
               "⚠️ DATA_READ_BLOCKED: peer link and Windows hosting state is not readable through generic data tools.")

    def candidate(path: pathlib.Path) -> bool:
        with contextlib.suppress(OSError):
            if (found := path.stat()).st_nlink > 1 and stat.S_ISREG(found.st_mode):
                return True
        return may_be_secret_file(path)

    def check(*paths: Any, root: pathlib.Path | None = None) -> str:
        for path in ([] if exempt else dict.fromkeys(map(pathlib.Path, paths))):
            if candidate(path) and any(is_secret_file(path, base) for base in (roots if root is None else [root])):
                return refusal
        return ""

    return check


def peer_state_edit_block(ctx: ToolContext, binding: Any, path: str) -> str:
    """Peer-state refusal reason for file editors (``edit_text``, ``edit_batch``, ``apply_patch``).

    Judges both the lexical spelling and the resolved target against every runtime root
    (including ``binding.state_drive_root``), with the same Cyber Pro exemption as
    ``peer_state_refusal`` and the ``settings.json`` guard.
    """
    roots = runtime_data_roots(ctx)
    state_drive = getattr(binding, "state_drive_root", None)
    if state_drive:
        with contextlib.suppress(OSError, ValueError, RuntimeError):
            resolved_drive = pathlib.Path(state_drive).expanduser().resolve(strict=False)
            if resolved_drive not in roots:
                roots.append(resolved_drive)
    candidates: list[pathlib.Path] = []
    target = getattr(binding, "target_path", None)
    if target is not None:
        candidates.append(pathlib.Path(target))
    raw = str(path or "").strip()
    if raw:
        raw_path = pathlib.Path(raw)
        with contextlib.suppress(OSError, RuntimeError):
            raw_path = raw_path.expanduser()
        if raw_path.is_absolute():
            candidates.append(raw_path)
        else:
            base = getattr(binding, "base_path", None)
            if base is not None:
                base_path = pathlib.Path(base)
                candidates.append(base_path / raw_path)
                if getattr(binding, "root", "") == "runtime_data":
                    from ouroboros.tool_access import normalize_root_relative, normalize_runtime_data_path

                    for normalized in (normalize_runtime_data_path(base_path, raw),
                                       normalize_root_relative(base_path, raw)):
                        if normalized and not pathlib.Path(normalized).is_absolute():
                            candidates.append(base_path / normalized)
    return _PEER_STATE_WRITE_REASON if peer_state_refusal(ctx, roots, write=True)(*candidates) else ""


def _binding_skill_control_plane_path(binding: Any) -> bool:
    """Apply the payload-sidecar vocabulary to a selected skill, wherever its payload physically lies. A person's own
    ``node_modules`` or ``__pycache__`` under another root is no skill provenance."""
    if not binding.skill_name:
        return False
    try:
        relative = binding.target_path.relative_to(binding.base_path)
    except ValueError:
        return False
    lowered = tuple(part.lower() for part in relative.parts)
    return bool(
        (lowered and lowered[-1] in SKILL_PAYLOAD_CONTROL_FILENAMES)
        or any(part in SKILL_PAYLOAD_CONTROL_DIRNAMES for part in lowered)
    )


def _skill_payload_parts(target: pathlib.Path, data_root: pathlib.Path) -> tuple[str, pathlib.Path] | None:
    """Return ``(bucket, payload_root)`` for a resolved data/skills payload path."""
    try:
        parts = target.relative_to(data_root).parts
    except ValueError:
        return None
    if len(parts) < 3 or parts[0].lower() != "skills" or parts[1].lower() not in SKILL_PAYLOAD_ALL_BUCKETS:
        return None
    return parts[1].lower(), data_root / "skills" / parts[1] / parts[2]


def _native_payload_block_reason(target: pathlib.Path, data_root: pathlib.Path) -> str:
    bucket, payload_root = _skill_payload_parts(target, data_root) or ("", data_root)
    if bucket != "native":
        return ""
    if (payload_root / ".seed-origin").is_file():
        return ("launcher-seeded data/skills/native/<skill>/ payloads are "
                "read/review only; edit their seed via root=system_repo")
    if not payload_root.is_dir():
        return ("data/skills/native/<skill>/ is not a user-managed payload yet; "
                "create new skills under data/skills/external/<skill>/")
    return ""


def _is_workspace_executor_control_state_path(target: pathlib.Path, data_root: pathlib.Path) -> bool:
    try:
        rel_parts = pathlib.Path(target).resolve(strict=False).relative_to(
            pathlib.Path(data_root).resolve(strict=False)
        ).parts
    except (OSError, ValueError):
        return False
    lowered = [str(part).casefold() for part in rel_parts]
    return "state" in lowered and "workspace_executor_processes" in lowered


def write_block_reason(ctx: ToolContext, binding: Any, path: str, *, operation: str = "write") -> str:
    """Why no file tool writes ``binding``'s resolved target, or "".

    The one rule ``write_file``, ``edit_text``, ``edit_batch`` and ``apply_patch`` ask about every target of a call
    before its first write (``operation="delete"`` for a patch's deletion). It judges the physical target the write
    will use, never a different spelling of it, under the running work's own mode (a consciousness wake at Acts is
    capped to Light on every install). Cyber Pro keeps only the caller's own protected artifacts and the task store's
    returned files."""
    from ouroboros.artifacts import artifact_store_path_block_reason
    from ouroboros.config import SETTINGS_PATH
    from ouroboros.consciousness_authority import task_mode_capped_light, task_runtime_mode
    from ouroboros.project_facts import project_store_access_block
    from ouroboros.protected_artifacts import block_reason_for_path
    from ouroboros.runtime_mode_policy import (
        is_protected_runtime_path, mode_allows_protected_write, mode_has_unrestricted_agency,
        normalize_repo_path, protected_write_block_message,
    )
    from ouroboros.settings_launch_inputs import settings_control_path
    from ouroboros.tools.tool_resolution import body_relative_path
    from ouroboros.workspace_copies import is_system_copy

    target, root = binding.target_path, binding.root
    data_root = pathlib.Path(binding.state_drive_root).resolve(strict=False)
    mode = task_runtime_mode(ctx)
    cyber = mode_has_unrestricted_agency(mode)
    if reason := block_reason_for_path(ctx, target, operation, binding):
        return f"protected artifact path blocked: {reason}"
    if (body_path := body_relative_path(ctx, binding, own_body_copy=is_system_copy(ctx))) is not None:
        relative = normalize_repo_path(body_path)
        from ouroboros.tools.registry import _authorized_managed_update_resolver

        if (is_protected_runtime_path(relative) and not mode_allows_protected_write(mode)
                and not _authorized_managed_update_resolver(ctx)):
            return protected_write_block_message(
                path=relative, runtime_mode=mode, action=binding.operation if operation == "write" else operation)
    if reason := peer_state_edit_block(ctx, binding, path):
        return reason
    if not cyber and (owner_path := settings_control_path(target, SETTINGS_PATH)) is not None:
        if owner_path != pathlib.Path(SETTINGS_PATH).expanduser() or task_mode_capped_light(getattr(ctx, "task_metadata", None)):
            return f"{owner_path.name} is owner-edited control-plane state"  # a capped work is shown no other way in
        return (f"{owner_path.name} is owner-edited control-plane state. Save a setting through /api/settings, declaring "
                "headers X-Ouroboros-Actor: ouroboros and X-Ouroboros-Task-Id: <your task id>; its answer names what "
                "changed and what stays the owner's own choice in Settings")
    if root in {"active_workspace", "system_repo"} and not binding.skill_name:
        return ""
    if root == "artifact_store" and (
            reason := artifact_store_path_block_reason(target, base_path=binding.base_path, runtime_mode=mode)):
        return f"artifact_store path blocked: {reason}"
    if not cyber:
        if reason := _native_payload_block_reason(target, data_root):
            return reason
        if _binding_skill_control_plane_path(binding) or is_skill_control_plane_path(target, data_root):
            return ("marketplace provenance, launcher seed and self-authored markers (.clawhub.json, .ouroboroshub.json, "
                    "SKILL.openclaw.md, .seed-origin, .self_authored.json), skill review, enablement and grants are "
                    "owner/review controlled. Edit the payload's own files under data/skills/ and use skill_review, the "
                    "Skills UI toggle or the grant flow")
        if is_skill_owner_state_alias(target, data_root):
            return "this file is another name of a skill's review, enablement or grant state"
        if any(_is_workspace_executor_control_state_path(target, item) for item in runtime_data_roots(ctx)):
            return ("workspace executor process records are owner/runtime control-plane state; use process and service "
                    "lifecycle tools instead of writing state/workspace_executor_processes directly")
        if root == "runtime_data" and not binding.skill_name and (  # a skill's own ``projects/`` folder is no store
                block := project_store_access_block(target.relative_to(binding.base_path).as_posix()
                                                    if target.is_relative_to(binding.base_path) else path)):
            return block
    return ""


def new_skill_targets(bindings: Iterable[Any]) -> list[Any]:
    """The targets with which a call begins a new external skill: its root manifest, where no payload stands yet."""
    return [item for item in bindings
            if item.source == "external" and not item.base_path.exists() and not is_skill_create_typo(
                payload_root=item.base_path, bucket="external",
                rel_within_payload=item.target_path.relative_to(item.base_path).as_posix())]


def missing_payload_answer(ctx: ToolContext, bindings: Iterable[Any]) -> tuple[str, str]:
    """``(refusal, note)`` of a call that writes into a skill payload nobody has begun and that it does not begin itself.

    Asked once per call, before its first write. A misspelled name would quietly become a new folder, so the call is
    asked for the right one; on Cyber Pro the work decides for itself, and its result says what the call began."""
    from ouroboros.consciousness_authority import task_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    bindings = list(bindings)
    begun = {item.base_path for item in new_skill_targets(bindings)}
    missing = next((item for item in bindings if item.source in SKILL_PAYLOAD_BUCKETS
                    and item.base_path not in begun and not item.base_path.exists()), None)
    if missing is None:
        return "", ""
    name = f"skills/{missing.source}/{missing.skill_name}"
    if mode_has_unrestricted_agency(task_runtime_mode(ctx)):
        return "", (f"⚠️ {name} did not exist: this call began a folder there. A new skill is a folder of skills/external "
                    "with its manifest (SKILL.md/skill.json) at the root")
    return (f"skill payload not found: {name}. Use an existing skill, or begin a new one with its manifest alone "
            f"(write_file root='skill_payload', bucket='external', skill_name='{missing.skill_name}', path='SKILL.md') "
            "and write its other files after it"), ""


def tagged_refusal(tag: str, reason: str) -> str:
    """A refusal in the calling tool's own words, unless the rule that gave it already speaks under its own code."""
    return f"{'' if reason.startswith('⚠️ ') else f'⚠️ {tag}: '}{reason.rstrip('.')}."


def is_runtime_secret_target(
    target: pathlib.Path, repo_root: pathlib.Path, *, data_root: pathlib.Path | None = None,
    ctx: ToolContext | None = None,
    include_owner_state: bool = True,
) -> bool:
    return make_runtime_secret_target_check(repo_root, data_root=data_root, ctx=ctx,
                                          include_owner_state=include_owner_state)(target)


def make_runtime_secret_target_check(
    repo_root: pathlib.Path, *, data_root: pathlib.Path | None = None,
    ctx: ToolContext | None = None,
    include_owner_state: bool = True,
) -> Callable[[pathlib.Path], bool]:
    """Prepare locations for one runtime-control command check, never across calls.

    Read-only typed state readers may exclude nonsecret owner mutation state.
    Only roots and candidate path names are retained. Each target still resolves
    and checks live owner-state aliases, peer state (``peer_link_store.is_secret_file``,
    in every mode) and file identity before admission.
    """
    from ouroboros.credential_shapes import SSH_CONTROL_HOME_NAME, owner_credential_locations
    from ouroboros.test_environment import private_scratch_home
    from ouroboros.tool_access import resource_root_path

    root = pathlib.Path(repo_root).resolve(strict=False)
    protected, allowed = owner_credential_locations(pathlib.Path.home())
    if (physical_home := private_scratch_home()) is not None:
        protected.append(physical_home / SSH_CONTROL_HOME_NAME)
    protected = [path.resolve(strict=False) for path in protected]
    # Host-selected task/output roots hold ordinary content. Their filenames
    # do not turn them into repository credentials, while resolved owner-state
    # aliases and VCS internals below retain their separate protection.
    content_roots = []
    if ctx is not None:
        for kind in ("task_drive", "artifact_store"):
            try:
                content_roots.append(resource_root_path(ctx, kind))
            except (AttributeError, OSError, TypeError, ValueError):
                break  # Keep earlier roots, matching the original short-circuit lookup.
    data_roots = runtime_data_roots(ctx) if ctx is not None else []
    if data_root is not None:
        data_roots.append(pathlib.Path(data_root).resolve(strict=False))
    data_roots = list(dict.fromkeys(data_roots))
    secret_candidates = [root / ".git" / "credentials", root / ".git" / "config"]
    for data in data_roots:
        try:
            secret_candidates.extend(candidate for candidate in data.iterdir()
                                     if candidate.is_file() and _is_runtime_secret_data_path(
                                         candidate.name, include_owner_state=include_owner_state))
        except OSError:
            pass
    try:
        secret_candidates.extend(candidate for candidate in root.iterdir()
                                 if candidate.is_file() and _is_runtime_secret_repo_path(candidate.name))
    except OSError:
        pass
    def is_secret(target: pathlib.Path) -> bool:
        target = pathlib.Path(target).resolve(strict=False)
        if target not in allowed and any(target.is_relative_to(path) for path in protected):
            return True
        task_content = any(target.is_relative_to(path) for path in content_roots)
        for data in data_roots:
            try:
                data_rel = target.relative_to(data).as_posix()
            except ValueError:
                data_rel = ""
            if data_rel and (
                (not task_content and _is_runtime_secret_data_path(
                    data_rel, include_owner_state=include_owner_state, data_root=data))
                or (include_owner_state and (_is_skill_owner_state_target(target, data)
                                            or is_skill_owner_state_alias(target, data)))
            ):
                return True
        try:
            rel = target.relative_to(root).as_posix()
        except ValueError:
            rel = target.as_posix()
        if _is_runtime_secret_repo_path(rel, credential_names=not task_content):
            return True
        return any(candidate.is_file() and target.exists() and target.samefile(candidate)
                   for candidate in secret_candidates)

    return is_secret
