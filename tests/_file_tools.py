"""The runtime-data and repository file helpers as dispatch calls them: on the target the one binder resolved."""

from __future__ import annotations

from ouroboros.tool_access import build_resolved_resource_binding
from ouroboros.tools import core, core_file_tools


def _bound(ctx, root, operation, path):
    return build_resolved_resource_binding(ctx, root=root, operation=operation, path=path)


def repo_read(ctx, path, **kwargs):
    return core_file_tools._repo_read(ctx, path, _bound(ctx, "active_workspace", "read", path), path, **kwargs)


def repo_list(ctx, path=".", **kwargs):
    return core_file_tools._repo_list(ctx, _bound(ctx, "active_workspace", "list", path), **kwargs)


def data_read(ctx, path, **kwargs):
    return core_file_tools._data_read(ctx, path, _bound(ctx, "runtime_data", "read", path), path, **kwargs)


def data_list(ctx, path=".", **kwargs):
    return core_file_tools._data_list(ctx, _bound(ctx, "runtime_data", "list", path), **kwargs)


def data_write(ctx, path, content, **kwargs):
    return core._write_file(ctx, path=path, content=content, root="runtime_data", **kwargs)


def repo_write(ctx, path="", content=None, files=None, **kwargs):
    return core._write_file(ctx, path=path, content=content, files=files, root="active_workspace", **kwargs)
