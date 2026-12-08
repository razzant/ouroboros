"""Deterministic pairwise byte measurement of the full assembled first request (messages + tools[]).

Measures BOTH ``messages`` and projected ``tools[]`` for a fixed minimal integrating task in Low/Max
and Nano using EACH revision's OWN assembly code (tip from the checkout, base from an offline
``git archive`` into a temporary directory). This keeps the pairwise ``tip <= base`` non-growth check
independent of manual schema token ceilings and catches growth anywhere in the assembled static prefix
(BIBLE, prompts, Body Map, Runtime context, Connections map, or standing/cold tool schemas).
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
from functools import lru_cache

from ouroboros.reference_books import UnmeasuredText

_OFFLINE_GIT = {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}

_MEASURE_SCRIPT = r'''
import json, os, pathlib, re, sys, tempfile
from types import SimpleNamespace

repo_dir = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo_dir))

tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="ob-first-req-")).resolve()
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
os.environ["OUROBOROS_DATA_DIR"] = str(data_dir)
os.environ["OUROBOROS_REPO_DIR"] = str(repo_dir)
os.environ["OUROBOROS_SETTINGS_PATH"] = str(settings_path)
os.environ["TZ"] = "UTC"

try:
    from ouroboros import context, context_fit
    from ouroboros.memory import Memory
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolContext, ToolRegistry
except Exception as exc:
    print(json.dumps({"absent": True, "reason": f"{type(exc).__name__}: {exc}"}))
    raise SystemExit(0)

if not (hasattr(context, "_capture_context_core") and hasattr(context, "_build_context_fit_plan")
        and callable(initial_tool_schemas)):
    print(json.dumps({"absent": True, "reason": "revision lacks first-request context fit API"}))
    raise SystemExit(0)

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
_SHORT_SHA_RE = re.compile(r'"git_sha"\s*:\s*"[0-9a-f]{7,40}"')
_VERSION_RE = re.compile(r'"version"\s*:\s*"[^"]+"')

def _normalize(text: str) -> str:
    for raw in (str(tmp_root), str(repo_dir)):
        text = text.replace(raw, "<RATCHET_PATH>")
    text = _ISO_RE.sub("2026-01-01T00:00:00Z", text)
    text = _SHORT_SHA_RE.sub('"git_sha":"0000000"', text)
    text = _SHA_RE.sub("0" * 40, text)
    text = _VERSION_RE.sub('"version":"0.0.0"', text)
    return text

results = {}
with task_settings_scope(snapshot):
    core = context._capture_context_core(env, memory, task, reg, ctx)
    for mode, key in (("low", "first_request_low_max"), ("nano", "first_request_nano")):
        schemas = initial_tool_schemas(reg, context_mode=mode)
        plan = context._build_context_fit_plan(
            env, core, task, preferred_mode=mode, tool_schemas=schemas, route_resolver=route_resolver,
        )
        msgs = plan.messages_for(mode)
        payload = _normalize(json.dumps({"messages": msgs, "tools": schemas}, ensure_ascii=False, sort_keys=True))
        results[key] = len(payload.encode("utf-8"))

import shutil
shutil.rmtree(tmp_root, ignore_errors=True)
print(json.dumps(results))
'''


def _measure_tree(tree_dir: pathlib.Path, label: str) -> dict[str, int] | None:
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _MEASURE_SCRIPT, str(tree_dir)],
            cwd=str(tree_dir),
            capture_output=True,
            timeout=120,
            env={**os.environ, **_OFFLINE_GIT, "LC_ALL": "C", "LANG": "C", "NO_PROXY": "127.0.0.1,localhost"},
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


@lru_cache(maxsize=8)
def _cached_revision_sizes(repo_str: str, ref: str) -> dict[str, int] | None:
    repo = pathlib.Path(repo_str)
    if not ref:
        return _measure_tree(repo, "working tree")
    with tempfile.TemporaryDirectory(prefix="ob-ratchet-base-") as td:
        base_dir = pathlib.Path(td) / "repo"
        base_dir.mkdir()
        try:
            archive = subprocess.run(
                ["git", "archive", ref],
                cwd=str(repo),
                capture_output=True,
                timeout=60,
                env={**os.environ, **_OFFLINE_GIT},
            )
            if archive.returncode != 0 or not archive.stdout:
                err = (archive.stderr.decode("utf-8", "replace").strip().splitlines() or ["git archive failed"])[-1]
                raise UnmeasuredText(f"{ref}: could not export revision tree ({err})")
            extract = subprocess.run(
                ["tar", "-xf", "-", "-C", str(base_dir)],
                input=archive.stdout,
                capture_output=True,
                timeout=60,
            )
            if extract.returncode != 0:
                err = (extract.stderr.decode("utf-8", "replace").strip().splitlines() or ["tar extract failed"])[-1]
                raise UnmeasuredText(f"{ref}: could not unpack revision tree ({err})")
        except (OSError, subprocess.SubprocessError) as exc:
            raise UnmeasuredText(f"{ref}: could not materialize revision tree: {exc}") from exc
        return _measure_tree(base_dir, ref)


def first_request_bytes(repo: pathlib.Path, mode_key: str, ref: str = "") -> int | None:
    """UTF-8 bytes of the full assembled first request (messages + tools[]) for ``mode_key``
    (``'first_request_low_max'`` or ``'first_request_nano'``) at the checkout or at ``ref``."""
    sizes = _cached_revision_sizes(str(pathlib.Path(repo).resolve()), ref)
    return None if sizes is None else sizes.get(mode_key)
