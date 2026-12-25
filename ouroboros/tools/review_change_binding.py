"""Select the physical resource guards must check before a change review runs."""

from __future__ import annotations

import pathlib
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable

from ouroboros.reviewer_slot_config import PanelCompositionError as ReviewChangeArgumentError

if TYPE_CHECKING:
    from ouroboros.tool_access_types import ResolvedResourceBinding
    from ouroboros.tools.tool_context import ToolContext


def assigned_review_root(ctx: ToolContext) -> pathlib.Path | None:
    """Ordinary working children may ask reviewers about their own physical work.

    Read access to another registered folder grants no review authority there.
    Cyber keeps its existing authority; a read-only child stays read-only.
    """
    from ouroboros.config import get_runtime_mode
    from ouroboros.contracts.task_constraint import normalize_task_constraint
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
    from ouroboros.tool_access import active_tool_profile

    profile = active_tool_profile(ctx)
    if profile == "local_readonly_subagent":
        raise ReviewChangeArgumentError("a read-only child cannot dispatch review_change")
    if profile != "acting_subagent" or mode_has_unrestricted_agency(get_runtime_mode()):
        return None
    constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
    if not constraint or not constraint.write_root:
        raise ReviewChangeArgumentError("review_change requires an assigned write root")
    from ouroboros.work_domain import settle

    return settle(constraint.write_root)


def require_system_review_authority(ctx: ToolContext) -> None:
    if assigned_review_root(ctx) is not None:
        raise ReviewChangeArgumentError("review_change is limited to the assigned work; subject=system is unavailable")


def review_workspace_binding(ctx: ToolContext, value: str) -> ResolvedResourceBinding:
    """Bind the selected review folder using the child start's existing read policy."""
    from ouroboros.tool_access_reads import capture_parent_workspace, child_start_folder_binding

    try:
        path = pathlib.Path(value).expanduser()
        if not path.is_absolute():
            parent = capture_parent_workspace(ctx)
            if not parent.get("root") or parent.get("availability") == "unavailable":
                raise ValueError("a relative workspace_root needs an available workspace; name an absolute folder")
            path = pathlib.Path(parent["root"]) / path
        # Presence still requires its VCS grant, against the actual physical selection.
        return replace(child_start_folder_binding(ctx, path, {}, exact=True), operation="vcs")
    except (OSError, ValueError, RuntimeError) as exc:
        raise ReviewChangeArgumentError(
            f"workspace_root {value!r} is not a registered folder this task can read: {exc}") from exc


def bind_review_change_dispatch(
    ctx: ToolContext, args: dict[str, Any], bind: Callable[..., ResolvedResourceBinding],
) -> ResolvedResourceBinding | None:
    """Dispatch binding for repo and reference reviews; result reviews bind no path."""
    root = str(args.get("root") or "active_workspace")
    if args.get("review_reference") is not None:
        from ouroboros.presence_authority import presence_ceiling_from_context

        if presence_ceiling_from_context(ctx) is None:
            return None  # Collection resolves its recorded subject independently.
        # A Presence call still needs a VCS resource grant at dispatch.
    elif root.strip() in {"", "active_workspace", "system_repo"} and any(
        str(args.get(key) or "").strip() == "system" for key in ("subject", "surface")
    ):
        # /review always reads the system, even when the room cannot supply a workspace.
        require_system_review_authority(ctx)
        root = "system_repo"
    elif isinstance(folder := args.get("workspace_root"), str) and folder.strip():
        return review_workspace_binding(ctx, folder)
    return bind(ctx, root=root, operation="vcs", path=".")


def review_git_root(start: pathlib.Path, *, timeout: int) -> pathlib.Path:
    """Use the selected directory's Git and keep the returned worktree's exact address."""
    import subprocess

    from ouroboros import work_domain
    from ouroboros.git_observation import git_output_line
    from ouroboros.tool_access_roots import refuse_unusable_work_root
    from ouroboros.tools.review_subject import _git_run
    from ouroboros.workspace_admission import matches_git_root

    try:
        refuse_unusable_work_root(start, launch=True)
        probe = _git_run(start, ["rev-parse", "--show-toplevel"], timeout=timeout)
        top = git_output_line(probe.stdout) if probe.returncode == 0 else ""
        if not top:
            raise ReviewChangeArgumentError(
                f"{start} is not inside a git repository; name a registered repository with workspace_root, or root=system_repo")
        candidate = pathlib.Path(top)
        if not candidate.is_absolute() or any(char in top for char in "\r\n\0") or any(
                "\udc80" <= char <= "\udcff" for char in top):
            raise ValueError("Git returned a worktree address that review cannot preserve")
        if spelling := work_domain.work_spelling(start):
            root = work_domain.mapped_host_path(top)
            relative = pathlib.Path(spelling).relative_to(root)
            if str(root) != top or (pathlib.PurePosixPath(top) / relative.as_posix()).as_posix() != (
                    work_domain.container_path(spelling)):
                raise ValueError("Review requires identical paths for Git's mapped worktree and the service")
            refuse_unusable_work_root(root, launch=True)
        else:
            root = work_domain.settle(candidate)
            ancestors = (start, *start.parents)
            if work_domain.is_work(root) or not (str(root) in map(str, ancestors) or any(
                    matches_git_root(ancestor, root) for ancestor in ancestors)):
                raise ValueError("Git's worktree root is not an ancestor in the selected folder's domain")
        return root
    except ReviewChangeArgumentError:
        raise
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise ReviewChangeArgumentError(f"Could not bind Git's worktree for {start}: {exc}") from exc
