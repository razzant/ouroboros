"""The user_files confinement: secret-name policy and path resolution.

The facade re-exports these definitions so existing imports and monkeypatch
targets retain the same bindings.
"""

from __future__ import annotations

import os
import pathlib

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotation-only imports (inert at runtime)
    from typing import Any


def _tool_access():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time.
    """
    from ouroboros import tool_access

    return tool_access


# The credential-shape dictionaries/regex live in ouroboros.credential_shapes
# (capinv-447): user_files READ authorization for the root principal is
# location-only, so this module must not import the name shapes at module
# level — only the MUTATION branch of user_files_path_block_reason reaches
# them, via a function-local import (pinned by the import-boundary test).


def _subagent_projects_read_hint(
    ctx: Any,
    resolved: pathlib.Path,
    hard_protected_roots: list[pathlib.Path],
) -> str:
    """A targeted refusal for a user_files path that actually lives inside the
    subagent-projects area: name root=subagent_projects with the exact relative
    path instead of steering the model at roots that cannot reach the target.
    Empty when the target is not there, the active profile cannot read that root,
    or the projects root is misconfigured to overlap a HARD drive (never steer a
    read at the control plane)."""
    try:
        profile_policy = _tool_access()._POLICY.get(_tool_access().active_tool_profile(ctx), {})
        if "read" not in profile_policy.get("subagent_projects", set()):
            return ""
        projects_root = _tool_access().resource_root_path(ctx, "subagent_projects")
        if any(
            _tool_access().path_is_relative_to(projects_root, hard) or _tool_access()._path_is_relative_to_casefold(projects_root, hard)
            for hard in hard_protected_roots
        ):
            return ""
        if not (
            _tool_access().path_is_relative_to(resolved, projects_root)
            or _tool_access()._path_is_relative_to_casefold(resolved, projects_root)
        ):
            return ""
        try:
            rel = str(resolved.relative_to(projects_root))
        except ValueError:
            rel = os.path.relpath(str(resolved), str(projects_root))
        rel = rel if rel not in ("", ".") else "."
        return (
            "this path is inside root=subagent_projects (the durable child-project "
            f"area); read it via root=subagent_projects, path={rel!r} "
            "(read/list/search only — no write/shell there by design: children "
            "write via write_surface=external_workspace, and the host "
            "checkpoint-commits dirty coop trees at root finalization)"
        )
    except Exception:
        return ""


def _delegated_capture_read_hint(ctx: Any, resolved: pathlib.Path) -> str:
    """A targeted refusal for a path that IS a delegated-run capture.

    The generic four-root text cannot bind ANOTHER task's artifact store, so an
    authorized orphan disposer was told to use roots that structurally cannot
    reach the capture it had been sent to dispose, and escalated a manual
    file-attach question to the owner instead. Name the route that exists.

    Derived from the PATH SHAPE alone: a refusal must not replay the custody
    log, so this states the owning task and the capture directory (both in the
    path) and names the tool, rather than resolving the run id.
    """
    try:
        from ouroboros.artifacts import DELEGATED_CAPTURE_PREFIX
        from ouroboros.headless import ARTIFACTS_DIR

        artifacts_root = (
            pathlib.Path(_tool_access().canonical_data_root(ctx)) / ARTIFACTS_DIR
        ).resolve(strict=False)
        parts = pathlib.Path(resolved).resolve(strict=False).relative_to(artifacts_root).parts
        if len(parts) < 3 or parts[1] != DELEGATED_CAPTURE_PREFIX:
            return ""
        return (
            f"this is a delegated-run capture owned by task {parts[0]} (capture directory "
            f"{parts[1]}/{parts[2]}); user_files never binds another task's artifact store. "
            "Dispose it with integrate_delegated_patch(run_id=...), which reads the patch and "
            "verifies it against the recorded sha256 manifest; while you are authorized to "
            "dispose it (the owning task is terminal and you are a top-level task), "
            "read_file(root='artifact_store') reaches this absolute path too"
        )
    except Exception:
        return ""


def runtime_owned_roots(ctx: Any) -> list[pathlib.Path]:
    """The drives and checkouts Ouroboros itself owns for this task, in every runtime mode.

    The system repo (or the bound body candidate), the serving checkout, the parent data
    drive (``ctx.drive_root``) and any child or budget drive carried in ``task_metadata``.
    A fact of ownership, not an access rule: the caller decides what it permits."""
    values: list[Any] = [
        getattr(ctx, "drive_root", None),
        getattr(ctx, "system_repo_dir", None) or getattr(ctx, "repo_dir", None),
        getattr(ctx, "serving_repo_dir", None),  # a bound body candidate never unprotects the running checkout
    ]
    meta = getattr(ctx, "task_metadata", {})
    if isinstance(meta, dict):
        values.extend(meta[key] for key in ("drive_root", "child_drive_root", "headless_child_drive_root",
                                            "budget_drive_root") if meta.get(key))
    roots: list[pathlib.Path] = []
    for value in values:
        try:
            roots.append(pathlib.Path(value).resolve(strict=False))
        except (OSError, TypeError, ValueError):
            continue
    return roots


def opened_files_dir(ctx: Any) -> pathlib.Path | None:
    """Where the documents stand that a person opened from chat in another program (``desktop_files``): the one place in
    the data folder that is theirs, for there they edit a document and save others beside it. None where a link stands
    in its stead: what that leads to is not theirs by it."""
    from ouroboros.desktop_files import OPENED_DIR

    place = _tool_access().canonical_data_root(ctx) / OPENED_DIR
    return place if place.resolve(strict=False) == place else None


def opened_from_chat(ctx: Any, target: pathlib.Path) -> bool:
    """Whether a resolved ``target`` lies among the documents a person opened from chat, in any letter case."""
    access, place = _tool_access(), opened_files_dir(ctx)
    return place is not None and (access.path_is_relative_to(target, place)
                                  or access._path_is_relative_to_casefold(target, place))


def ouroboros_owns(ctx: Any, target: pathlib.Path) -> bool:
    """Whether a resolved ``target`` lies in the drives and checkouts Ouroboros itself owns, in any letter case, and is
    no document a person opened from chat."""
    access = _tool_access()
    inside = any(access.path_is_relative_to(target, root) or access._path_is_relative_to_casefold(target, root)
                 for root in (access.canonical_data_root(ctx), *runtime_owned_roots(ctx)))
    return inside and not opened_from_chat(ctx, target)


def user_files_path_block_reason(
    ctx: Any,
    candidate: pathlib.Path,
    *,
    allow_protected_descendants: bool = False,
    operation: str = "",
) -> str:
    """Return a block reason when candidate is not an external user file.

    Ordinary reads follow location checks and return unchanged bytes. Children
    inherit their parent's read reach; their write/action ceilings remain separate.
    Mutations additionally protect known credential leaves and physical owner
    stores through credential_shapes; ordinary .config/Library/settings files
    and the exact SSH config are not rejected as credential stores by name.
    Cyber Pro follows the existing per-operation agency exemption below.
    """

    resolved = pathlib.Path(candidate).expanduser().resolve(strict=False)
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
    from ouroboros.tool_access import active_tool_profile

    read_only = operation in _tool_access()._READ_OPS
    if mode_has_unrestricted_agency(get_runtime_mode()) and (read_only or active_tool_profile(ctx) != "local_readonly_subagent"):
        return ""
    home = _tool_access()._user_files_root()
    outside_home = not _tool_access().path_is_relative_to(resolved, home) and not _tool_access()._path_is_relative_to_casefold(resolved, home)

    # External-workspace mode lifts home confinement, so the runtime's own roots are
    # enumerated explicitly here — otherwise a child-drive control path (e.g.
    # <child_drive>/memory) would slip through.
    hard_protected_roots = runtime_owned_roots(ctx)  # the data/repo/budget drives THEMSELVES
    protected_roots: list[pathlib.Path] = []
    for root in hard_protected_roots:
        protected_roots.append(root)
        parent = root.parent.resolve(strict=False)
        if root.name in {"repo", "data"} and _tool_access().path_is_relative_to(parent, home):
            # The workspace PARENT is a SOFT boundary (keeps user_files out of ~/Ouroboros at large);
            # it is deliberately NOT a hard root, so the Deliverables sibling under it stays allowed.
            protected_roots.append(parent)
    # The configured Deliverables container is an INTENDED user-output root, allowed past the
    # workspace-overlap guard — but ONLY when it is a genuine sibling: a misconfigured
    # OUROBOROS_DELIVERABLES_ROOT that overlaps or contains a HARD data/repo/budget drive must NOT
    # open a bypass. The outside-home, credential, and hidden-name checks still apply regardless.
    in_deliverables = False
    try:
        _deliverables = _tool_access()._deliverables_root()
        _deliverables_safe = not any(
            _tool_access().path_is_relative_to(_deliverables, pr) or _tool_access()._path_is_relative_to_casefold(_deliverables, pr)
            or _tool_access().path_is_relative_to(pr, _deliverables) or _tool_access()._path_is_relative_to_casefold(pr, _deliverables)
            for pr in hard_protected_roots
        )
        if _deliverables_safe and (
            _tool_access().path_is_relative_to(resolved, _deliverables) or _tool_access()._path_is_relative_to_casefold(resolved, _deliverables)
        ):
            in_deliverables = True
    except Exception:
        in_deliverables = False
    # External-workspace tasks may reach host scratch outside home (/tmp, /build,
    # sibling checkouts). The runtime-overlap guard BELOW still runs on the full
    # path, so the Ouroboros repo/data drive stays protected even when home
    # confinement is lifted. The safe Deliverables container is an intended output
    # root wherever APP_ROOT put it (#1239) — only that subtree, and never past a
    # user-files jail, whose own Deliverables default lives inside it.
    from ouroboros.tool_access_reads import outside_home_allowed, read_allows_outside_home
    if outside_home and not (in_deliverables and not (os.environ.get("OUROBOROS_USER_FILES_ROOT") or "").strip()):
        allow_outside = read_allows_outside_home(ctx) if read_only else outside_home_allowed(ctx)
        if not allow_outside:
            return f"path is outside user home {home}"
    if not in_deliverables:
        for protected in protected_roots:
            overlaps_protected = _tool_access().path_is_relative_to(resolved, protected) or _tool_access()._path_is_relative_to_casefold(resolved, protected)
            contains_protected = _tool_access().path_is_relative_to(protected, resolved) or _tool_access()._path_is_relative_to_casefold(protected, resolved)
            if (overlaps_protected and not opened_from_chat(ctx, resolved)) or (
                not allow_protected_descendants and contains_protected
            ):
                # Name the root that ACTUALLY contains the target (the v6.54.3
                # shell_cwd_block_message lesson applied to this surface): the
                # subagent-projects area lives under the SOFT ~/Ouroboros parent,
                # so every coop-tree read used to get a message naming four roots
                # that cannot reach it while omitting the one that can. MESSAGE
                # ONLY — subagent_projects stays a read-only root (no user_files
                # write carve-out), and a target inside a HARD drive never takes
                # this branch.
                projects_hint = _subagent_projects_read_hint(ctx, resolved, hard_protected_roots)
                if projects_hint:
                    return projects_hint
                capture_hint = _delegated_capture_read_hint(ctx, resolved)
                if capture_hint:
                    return capture_hint
                return "path overlaps the Ouroboros repo/runtime workspace" + (
                    "" if operation in {"shell", "service"} else  # a process has a cwd, not a root
                    "; use root=active_workspace, root=task_drive, root=artifact_store, or root=skill_payload instead"
                )

    if operation in _tool_access()._READ_OPS:
        # Root READ authorization is location-only (capinv-447 / В23=A) — the
        # name shapes are never consulted here, so this branch must stay free
        # of any credential_shapes import (import-boundary test).
        return ""
    from ouroboros.credential_shapes import user_files_mutation_shape_reason

    return user_files_mutation_shape_reason(resolved, home)


def deliverables_process_roots(ctx: Any) -> list[pathlib.Path]:
    """The safe Deliverables container as a second user_files process root where APP_ROOT put it
    outside the user-files home (#1239): the subtree a file write already reaches, judged by the
    same block reason. None under a user-files jail, inside home (covered) or while undecided."""
    if (os.environ.get("OUROBOROS_USER_FILES_ROOT") or "").strip():
        return []
    from ouroboros.launch_roots import WorkRootUnavailable

    try:
        root = _tool_access()._deliverables_root()
    except WorkRootUnavailable:
        return []  # cwd=user_files names the refusal; no unrelated cwd meets it
    home = _tool_access()._user_files_root()
    if _tool_access().path_is_relative_to(root, home) or _tool_access()._path_is_relative_to_casefold(root, home):
        return []
    return [] if user_files_path_block_reason(ctx, root) else [root]


def expand_user_home(text: str, home: pathlib.Path) -> pathlib.Path:
    """What ``~`` names, for a file tool and for a command's folder alike: the CONFIGURED user_files home (the jail),
    NOT the operating system's, or OUROBOROS_USER_FILES_ROOT isolation would end at a ``~/...`` path. A jail has a
    single home, so ``~name/sub`` is ``<home>/sub`` there; without one ``~name`` is that account's own home. Where the
    path may lead is judged by the caller, like any absolute path."""
    name, _slash, rest = text[1:].replace("\\", "/").partition("/")
    if name and not (os.environ.get("OUROBOROS_USER_FILES_ROOT") or "").strip():
        try:
            home = pathlib.Path(f"~{name}").expanduser()
        except RuntimeError:
            home = None
        if home is None or not home.is_dir():  # Windows spells any name as a folder beside the current account's
            raise UserFilesPathBlockedError(f"~{name} names no account here: use ~/ for the home, or an absolute path")
    return (home / rest.lstrip("/")).resolve(strict=False)


def spell_out_home(text: str) -> str:
    """``~/…`` as the absolute path it names, no link on the way followed: a guard judges the name that was written
    (``~/.bashrc``), the binder the file a link leads to. Any other spelling as it came: ``~$draft.docx`` is a file's
    name."""
    name, _slash, rest = text.strip().replace("\\", "/").partition("/")
    return str(pathlib.Path(f"{_tool_access()._user_files_root()}/{rest}")) if name == "~" else text


def foreign_path_reason(text: str) -> str:
    """Why an absolute spelling of another operating system (``C:\\x`` on POSIX) is no path here, or "": resolved from
    the current folder it would invent a file of that name there."""
    if _tool_access().is_absolute_path_text(text) and not pathlib.Path(text).anchor:
        return f"{text} is an absolute path of another operating system and names nothing on this one"
    return ""


class UserFilesPathBlockedError(ValueError):
    """Typed user_files confinement refusal (a POLICY denial, not an I/O failure).

    Subclasses ``ValueError`` so every existing generic handler keeps working;
    the read-surface wrappers (read_file/list_files/search_code) render it with
    the typed ``⚠️ USER_FILES_PATH_BLOCKED`` prefix so the outcome axis can
    partition it into ``execution.policy_denials`` (v6.57.0) instead of the
    generic ``error`` status that falsely degraded a shipped task to
    ``tool_failure``."""


def user_files_container_base(target: pathlib.Path, home_base: pathlib.Path) -> pathlib.Path | None:
    """Physical container base for a Deliverables user_files target outside home (None for other paths so
    Presence ceilings and Safety Supervisor write fast-paths keep home as the physical base)."""
    access = _tool_access()
    try:
        deliverables = access._deliverables_root()
        if access.path_is_relative_to(target, deliverables) or access._path_is_relative_to_casefold(target, deliverables):
            return deliverables
    except (OSError, TypeError, ValueError, RuntimeError):
        pass
    return None


def resolve_user_file_path(
    ctx: Any,
    path: str,
    *,
    allow_protected_descendants: bool = False,
    allow_outside_home: bool = False,
    operation: str = "",
) -> pathlib.Path:
    """Resolve a user_files path under the user's home, Deliverables, or an admitted outside-home host path.

    Absolute paths outside home/Deliverables are rejected early unless ``read_allows_outside_home`` (reads)
    or ``outside_home_allowed`` (external workspace or unjailed host-shell top-level principal) admits them,
    and ``user_files_path_block_reason`` below enforces runtime-root and credential-mutation guards."""

    raw_text = str(path or ".").strip() or "."
    if reason := foreign_path_reason(raw_text):
        raise UserFilesPathBlockedError(f"user_files path blocked: {reason}")
    home = _tool_access()._user_files_root()
    if raw_text.startswith("~"):
        raw_text = str(expand_user_home(raw_text, home))
    # is_absolute_path_text gives consistent cross-platform absolute detection
    # (drive-less "/x" roots and "C:\\x"/"\\\\unc" are all absolute) so Windows
    # does not silently treat a rooted path as home-relative.
    if _tool_access().is_absolute_path_text(raw_text):
        candidate = pathlib.Path(raw_text).resolve(strict=False)
        # External-workspace tasks legitimately reach host scratch outside home
        # (/tmp, /build, sibling checkouts) — for them the generic
        # user_files_path_block_reason below stays the authority, mirroring its
        # own is_external_workspace carve-out.
        from ouroboros.config import get_runtime_mode
        from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
        from ouroboros.tool_access import active_tool_profile

        read_only = operation in _tool_access()._READ_OPS
        cyber = mode_has_unrestricted_agency(get_runtime_mode()) and (read_only or active_tool_profile(ctx) != "local_readonly_subagent")
        from ouroboros.tool_access_reads import outside_home_allowed, read_allows_outside_home
        if not allow_outside_home and not cyber:
            home_resolved = home.resolve(strict=False)
            # Case-insensitive-platform parity with the user_files_path_block_reason
            # authority: a differently-cased safe home path must not be rejected
            # early where the casefold-aware guard would accept it (review round 7).
            inside_home = _tool_access().path_is_relative_to(candidate, home_resolved) or _tool_access()._path_is_relative_to_casefold(
                candidate, home_resolved
            )
            inside_deliverables = False
            if not inside_home:
                try:
                    deliverables_resolved = _tool_access()._deliverables_root().resolve(strict=False)
                    inside_deliverables = _tool_access().path_is_relative_to(
                        candidate, deliverables_resolved
                    ) or _tool_access()._path_is_relative_to_casefold(candidate, deliverables_resolved)
                except (OSError, ValueError):
                    inside_deliverables = False
            allow_outside = True
            if not inside_home and not inside_deliverables:
                allow_outside = read_allows_outside_home(ctx) if read_only else outside_home_allowed(ctx)
            if not allow_outside:
                raise UserFilesPathBlockedError(
                    "user_files path blocked: absolute path "
                    f"{raw_text!r} is outside the user_files home ({home_resolved}). "
                    "Use root='active_workspace' for workspace paths, or a "
                    "home-relative path (e.g. 'Desktop/file.txt') for user files."
                )
    else:
        # safe_relpath has already normalized any Windows backslash to a POSIX '/', so the
        # directory test below is separator-correct on every platform.
        rel = _tool_access().safe_relpath(raw_text)
        home_candidate = home / rel
        if "/" in rel.strip("/") or home_candidate.exists():
            # An explicit placement (a path WITH a directory — Desktop/..., Downloads/..., a subdir)
            # OR a bare name that ALREADY EXISTS under home (an existing file or directory such as
            # `Desktop`) is honored under the owner home exactly as given. This keeps read/list/search
            # of existing user files and directory names home-relative — only a genuinely NEW unnamed
            # output is containerized.
            candidate = home_candidate.resolve(strict=False)
        else:
            # A bare name with no directory that does NOT already exist under home is an unnamed NEW
            # deliverable: route it into the visible Deliverables container instead of cluttering the
            # home root (a later read of the same bare name resolves there too, staying consistent).
            candidate = (_tool_access()._deliverables_root() / rel).resolve(strict=False)
    reason = user_files_path_block_reason(
        ctx,
        candidate,
        allow_protected_descendants=allow_protected_descendants,
        operation=operation,
    )
    if reason:
        raise UserFilesPathBlockedError(f"user_files path blocked: {reason}")
    return candidate
