"""Retained runtime-control command policy, restricted action identity and the peer state exclusion.

File readers do not use credential shapes or helper-only exclusions; with the
writers they share Files' peer state exclusion (``peer_state_refusal``). The
runtime target predicates below serve the existing shell-control policy;
the profile predicate also serves browser actions and origin delegation.
"""

from __future__ import annotations

import contextlib
import pathlib
import posixpath
import stat
from typing import TYPE_CHECKING, Any, Callable

from ouroboros.contracts.skill_payload_policy import (
    SKILL_OWNER_STATE_FILENAMES as _SKILL_OWNER_STATE_FILENAMES,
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
    keeps the exemption the skill owner-state and ``settings.json`` guards have. Only a candidate is judged whole: what
    ``may_be_secret_file`` names (a peer state name or folder, a link) or a file with a second hard link (the
    registry, the bindings record or the hosting state under another name), so a walk pays a name check per entry.
    """
    from ouroboros.config import get_runtime_mode
    from ouroboros.peer_link_store import is_secret_file, may_be_secret_file
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    exempt = mode_has_unrestricted_agency(get_runtime_mode())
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
