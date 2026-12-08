"""Deterministic pairwise byte measurement of the full assembled first request (messages + tools[]).

Measures BOTH ``messages`` and projected ``tools[]`` for a fixed minimal integrating task in Low/Max
and Nano using EACH revision's OWN assembly code (tip from the checkout, base from an offline
``git archive`` into a temporary directory). This keeps the pairwise ``tip <= base`` non-growth check
independent of manual schema token ceilings and catches growth anywhere in the assembled static prefix
(BIBLE, prompts, Body Map, Runtime context, Connections map, or standing/cold tool schemas).
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile
from functools import lru_cache

from ouroboros.reference_books import UnmeasuredText

_OFFLINE_GIT = {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}
_PASS_THROUGH_ENV = ("PATH", "SYSTEMROOT", "COMSPEC", "WINDIR", "PATHEXT", "TMP", "TEMP", "TMPDIR", "TERM")

_MEASURE_SCRIPT = r'''
import json, os, pathlib, re, sys, tempfile
from types import SimpleNamespace

repo_dir = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo_dir))

with tempfile.TemporaryDirectory(prefix="ob-first-req-", suffix=".noindex") as _td:
    tmp_root = pathlib.Path(_td).resolve()
    data_dir = tmp_root / "data"
    home_dir = tmp_root / "home"
    (data_dir / "memory").mkdir(parents=True, exist_ok=True)
    home_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "memory" / "identity.md").write_text("I am Ouroboros.\n", encoding="utf-8")
    (data_dir / "memory" / "scratchpad.md").write_text("Active notes.\n", encoding="utf-8")
    (data_dir / "memory" / "WORLD.md").write_text("# World\nLocal workstation.\n", encoding="utf-8")
    settings_path = data_dir / "settings.json"
    settings_path.write_text(json.dumps({
        "OUROBOROS_RUNTIME_MODE": "light",
        "OUROBOROS_SUBAGENTS": {"enabled": True, "items": []},
    }), encoding="utf-8")

    os.environ["HOME"] = str(home_dir)
    os.environ["USERPROFILE"] = str(home_dir)
    os.environ["OUROBOROS_DATA_DIR"] = str(data_dir)
    os.environ["OUROBOROS_REPO_DIR"] = str(repo_dir)
    os.environ["OUROBOROS_SETTINGS_PATH"] = str(settings_path)
    os.environ["OUROBOROS_PYTEST_ACTIVE"] = "1"
    os.environ["TZ"] = "UTC"

    try:
        from ouroboros import context, context_fit
        from ouroboros.memory import Memory
        from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot
        from ouroboros.tool_policy import initial_tool_schemas
        from ouroboros.tools.registry import ToolContext, ToolRegistry
    except ModuleNotFoundError as exc:
        if str(getattr(exc, "name", "") or "").startswith("ouroboros."):
            print(json.dumps({"absent": True, "reason": f"{type(exc).__name__}: {exc}"}))
            raise SystemExit(0)
        raise
    except ImportError as exc:
        if any(tok in str(exc) for tok in ("task_settings_scope", "initial_tool_schemas", "_capture_context_core")):
            print(json.dumps({"absent": True, "reason": f"{type(exc).__name__}: {exc}"}))
            raise SystemExit(0)
        raise

    if not (hasattr(context, "_capture_context_core") and hasattr(context, "_build_context_fit_plan")
            and callable(initial_tool_schemas)):
        print(json.dumps({"absent": True, "reason": "revision lacks first-request context fit API"}))
        raise SystemExit(0)

    # Pin environment-dependent probes identically across checkout (tip) and git-archive (base)
    # so .git presence, branch name length, and live host disk free space never bias comparisons.
    context.get_git_info = lambda *_a, **_kw: ("ouroboros", "0" * 40)
    if hasattr(context, "official_update_projection"):
        context.official_update_projection = lambda *_a, **_kw: {"status": "unchecked"}
    try:
        from ouroboros import context_runtime_facts
        if hasattr(context_runtime_facts, "disk_view"):
            context_runtime_facts.disk_view = lambda *_a, **_kw: {
                "observed_at": "2026-01-01T00:00:00Z", "free_bytes": 100_000_000_000, "free_gb": 100.0,
            }
    except Exception:
        pass
    try:
        from ouroboros import utils as _utils
        if hasattr(_utils, "get_git_info"):
            _utils.get_git_info = lambda *_a, **_kw: ("ouroboros", "0" * 40)
    except Exception:
        pass

    env = SimpleNamespace(
        repo_dir=repo_dir,
        drive_root=data_dir,
        repo_path=lambda p: repo_dir / p,
        drive_path=lambda p: data_dir / p,
    )
    reg = ToolRegistry(repo_dir=repo_dir, drive_root=data_dir)
    ctx = ToolContext(repo_dir=repo_dir, drive_root=data_dir, task_id="size-ratchet-task")
    reg.set_context(ctx)
    memory = Memory(drive_root=data_dir, repo_dir=repo_dir)
    task = {
        "id": "size-ratchet-task",
        "type": "task",
        "text": "Inspect the repository and report status.",
        "chat_id": 1,
        "created_at": "2026-01-01T00:00:00Z",
    }
    snapshot = task_settings_snapshot(
        {"OUROBOROS_RUNTIME_MODE": "light", "OUROBOROS_SUBAGENTS": {"enabled": True, "items": []}},
        {},
    )
    route_resolver = lambda *_a, **_kw: (
        {"model": "openai/gpt-5.4", "provider": "openrouter"},
        SimpleNamespace(route_fp="ratchet-route", status="asserted", stale=False, window_tokens=1_000_000),
    )
    context_fit._route_calibration_ratio = lambda *_a, **_kw: 1.0

    _ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")
    _SHA_RE = re.compile(r"\b[0-9a-f]{40}\b")
    _SHORT_SHA_RE = re.compile(r'\\?"git_sha\\?"\s*:\s*\\?"[0-9a-f]{7,40}\\?"')
    _VERSION_RE = re.compile(r'\\?"version\\?"\s*:\s*\\?"[^"\\]+\\?"')

    def _path_variants(p: pathlib.Path) -> list[str]:
        forms = []
        for s in (str(p), p.as_posix()):
            j1 = json.dumps(s)[1:-1]
            j2 = json.dumps(j1)[1:-1]
            for cand in (j2, j1, s):
                if cand and cand not in forms:
                    forms.append(cand)
        return sorted(forms, key=len, reverse=True)

    path_tokens = _path_variants(tmp_root) + _path_variants(repo_dir)

    def _normalize(text: str) -> str:
        text = text.replace("\\r\\n", "\\n").replace("\r\n", "\n")
        for raw in path_tokens:
            text = text.replace(raw, "<RATCHET_PATH>")
        text = _ISO_RE.sub("2026-01-01T00:00:00Z", text)
        text = _SHORT_SHA_RE.sub('"git_sha":"0000000"', text)
        text = _SHA_RE.sub("0" * 40, text)
        text = _VERSION_RE.sub('"version":"0.0.0"', text)
        return text

    results = {}
    with task_settings_scope(snapshot):
        core = context._capture_context_core(env, memory, task, None, ctx, tool_registry=reg)
        for mode, key in (("low", "first_request_low_max"), ("nano", "first_request_nano")):
            schemas = initial_tool_schemas(reg, context_mode=mode)
            plan = context._build_context_fit_plan(
                env, core, task, preferred_mode=mode, tool_schemas=schemas, route_resolver=route_resolver,
            )
            msgs = plan.messages_for(mode)
            payload = _normalize(json.dumps({"messages": msgs, "tools": schemas}, ensure_ascii=False, sort_keys=True))
            results[key] = len(payload.encode("utf-8"))
    print(json.dumps(results))
'''


def _isolated_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in _PASS_THROUGH_ENV if k in os.environ}
    env.update(_OFFLINE_GIT)
    env.update({"LC_ALL": "C", "LANG": "C", "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
    return env


def _measure_tree(tree_dir: pathlib.Path, label: str) -> dict[str, int] | None:
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _MEASURE_SCRIPT, str(tree_dir)],
            cwd=str(tree_dir),
            capture_output=True,
            timeout=120,
            env=_isolated_env(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise UnmeasuredText(f"{label}: first-request assembler did not answer: {exc}") from exc
    if done.returncode != 0:
        err = (done.stderr.decode("utf-8", "replace").strip().splitlines() or ["no output"])[-1]
        raise UnmeasuredText(f"{label}: first-request assembler failed: {err}")
    try:
        data = json.loads(done.stdout.decode("utf-8").strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise UnmeasuredText(f"{label}: first-request assembler returned unreadable output: {exc}") from exc
    if isinstance(data, dict) and data.get("absent"):
        return None
    if not isinstance(data, dict) or not all(isinstance(v, int) for v in data.values()):
        raise UnmeasuredText(f"{label}: unexpected first-request payload: {data!r}")
    return data


def _extract_tar_bytes(raw: bytes, dest: pathlib.Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
        root = dest.resolve()
        members = []
        for member in tf.getmembers():
            if member.name.startswith(("ouroboros/mermaid_env/", "docs/assets/")):
                continue
            target = (dest / member.name).resolve()
            if root != target and root not in target.parents:
                raise ValueError(f"unsafe archive path: {member.name}")
            members.append(member)
        if sys.version_info >= (3, 12):
            tf.extractall(dest, members=members, filter="data")
        else:
            tf.extractall(dest, members=members)


_ARCHIVE_SKIP_TOP = frozenset({
    "tests", "site", "android", "packaging", "devtools", ".github", "benchmarks",
    "assets", "docs_assets", "web", "scripts", "notebooks",
})


def _archive_top_entries(repo: pathlib.Path, ref: str) -> list[str]:
    listed = subprocess.run(
        ["git", "ls-tree", "--name-only", ref],
        cwd=str(repo),
        capture_output=True,
        timeout=30,
        env={**os.environ, **_OFFLINE_GIT},
    )
    if listed.returncode != 0:
        return []
    return [name for name in listed.stdout.decode("utf-8", "replace").splitlines()
            if name and name not in _ARCHIVE_SKIP_TOP]


@lru_cache(maxsize=8)
def _cached_revision_sizes(repo_str: str, ref: str) -> dict[str, int] | None:
    repo = pathlib.Path(repo_str)
    if not ref:
        return _measure_tree(repo, "working tree")
    with tempfile.TemporaryDirectory(prefix="ob-ratchet-base-", suffix=".noindex") as td:
        base_dir = pathlib.Path(td) / "repo"
        base_dir.mkdir()
        try:
            entries = _archive_top_entries(repo, ref)
            cmd = ["git", "archive", "--format=tar", ref, "--", *entries] if entries else ["git", "archive", "--format=tar", ref]
            archive = subprocess.run(
                cmd,
                cwd=str(repo),
                capture_output=True,
                timeout=60,
                env={**os.environ, **_OFFLINE_GIT},
            )
            if archive.returncode != 0 or not archive.stdout:
                err = (archive.stderr.decode("utf-8", "replace").strip().splitlines() or ["git archive failed"])[-1]
                raise UnmeasuredText(f"{ref}: could not export revision tree ({err})")
            _extract_tar_bytes(archive.stdout, base_dir)
        except (OSError, ValueError, tarfile.TarError, subprocess.SubprocessError) as exc:
            raise UnmeasuredText(f"{ref}: could not materialize revision tree: {exc}") from exc
        return _measure_tree(base_dir, ref)


def first_request_bytes(repo: pathlib.Path, mode_key: str, ref: str = "") -> int | None:
    """UTF-8 bytes of the full assembled first request (messages + tools[]) for ``mode_key``
    (``'first_request_low_max'`` or ``'first_request_nano'``) at the checkout or at ``ref``."""
    sizes = _cached_revision_sizes(str(pathlib.Path(repo).resolve()), ref)
    return None if sizes is None else sizes.get(mode_key)
