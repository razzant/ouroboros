"""The assembled first request (``messages`` and ``tools[]``) of one small fixed task, as text, for the pairwise size rule.

Each revision assembles it in Low, Max and Nano with its OWN code: the change as the checkout stands, its base from an
offline ``git archive``. The request also states facts of the computer that builds it: other servers' pids, the power
source, free disk, the length of its own folder's path. One revision read twice would differ by them and the rule would
blame the change, so both are unpacked into folders of one shape, no program is asked and no sensor is read.
"""
from __future__ import annotations

import collections
import functools
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

from ouroboros.reference_books import UnmeasuredText

_OFFLINE_GIT = {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}
_PASS_THROUGH_ENV = ("PATH", "SYSTEMROOT", "COMSPEC", "WINDIR", "PATHEXT", "TMP", "TEMP", "TMPDIR", "TERM")

_MEASURE_SCRIPT = r'''
import datetime, importlib, json, os, pathlib, subprocess, sys
from types import SimpleNamespace

repo_dir = pathlib.Path(sys.argv[1]).resolve()

# Establish entry-point absence directly from the exported source BEFORE importing so that a
# broken transitive dependency inside a present assembler propagates as UnmeasuredText instead
# of being silently misclassified as "absent".
_REQUIRED_ENTRYPOINTS = (
    ("ouroboros/context.py", ("def _capture_context_core", "_build_context_fit_plan")),
    ("ouroboros/context_fit.py", ("def build_context_fit_plan",)),
    ("ouroboros/tool_policy.py", ("def initial_tool_schemas",)),
    ("ouroboros/settings_integrity.py", ("def task_settings_scope", "def task_settings_snapshot")),
    ("ouroboros/loop_messages.py", ("def context_facts_line",)),
    ("ouroboros/context_measurement.py", ("def measure_main_fit",)),
    ("ouroboros/send_clock.py", ("def main_clock_policy", "def render_clock_note")),
)
for _rel, _symbols in _REQUIRED_ENTRYPOINTS:
    _p = repo_dir / _rel
    if not _p.is_file():
        print(json.dumps({"absent": True, "reason": f"missing entry file {_rel}"}))
        raise SystemExit(0)
    _src = _p.read_text(encoding="utf-8", errors="replace")
    for _sym in _symbols:
        if _sym not in _src:
            print(json.dumps({"absent": True, "reason": f"missing entry symbol {_sym} in {_rel}"}))
            raise SystemExit(0)

sys.path.insert(0, str(repo_dir))

def measure(tmp_root):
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

    from ouroboros import context, context_fit, llm_messages, loop, loop_messages, send_clock
    from ouroboros.context_measurement import measure_main_fit
    from ouroboros.memory import Memory
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    # What this computer says at the moment of the reading is not the change's. No program answers here (git, pgrep, ps),
    # and the two readings that need none stand still; a base older than such a fact does not state it.
    def no_program(self, args, *_a, **_kw):
        raise FileNotFoundError(2, "a measured request asks no program", str(args)[:80])
    subprocess.Popen.__init__ = no_program
    disk = {"observed_at": "2026-01-01T00:00:00Z", "free_bytes": 100_000_000_000, "free_gb": 100.0}
    for name, reading, still in (("stay_awake", "on_mains", lambda: True),
                                 ("context_runtime_facts", "disk_view", lambda *_a, **_kw: disk)):
        try:
            setattr(importlib.import_module(f"ouroboros.{name}"), reading, still)
        except ImportError:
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

    unsent = getattr(llm_messages, "HOST_ONLY_MESSAGE_KEYS", ())  # the host's own marks on a message

    def sent(value):
        if isinstance(value, list):
            return [sent(item) for item in value]
        return {key: sent(item) for key, item in value.items() if key not in unsent} if isinstance(value, dict) else value

    results = {}
    with task_settings_scope(snapshot):
        core = context._capture_context_core(env, memory, task, None, ctx, tool_registry=reg)
        for mode in ("low", "max", "nano"):
            schemas = initial_tool_schemas(reg, context_mode=mode)
            plan = context._build_context_fit_plan(
                env, core, task, preferred_mode=mode, tool_schemas=schemas, route_resolver=route_resolver,
            )
            msgs = list(plan.messages_for(mode))
            disp = measure_main_fit(plan, msgs, schemas, profile=f"owner_{mode}", rendered_mode=mode, round_id="ratchet:round:1")
            usage = {}
            facts_ctx = SimpleNamespace(
                round_idx=1, active_context_mode=mode, active_model="openai/gpt-5.4",
                active_effort="medium", messages=msgs, context_fit_plan=plan,
                tools=reg, tool_schemas=schemas, accumulated_usage=usage,
            )
            loop._remember_main_fit(facts_ctx, disp)
            facts_line = loop_messages.context_facts_line(
                facts_ctx, money={"wallet": None, "tree": None, "cost_ceiling": None},
                measured=True, focus_fact="", subagents_fact=loop_messages.subagents_fact_line(),
                now=1767225600.0,
            )
            msgs.append({"role": "user", "content": facts_line})
            clock_policy = send_clock.main_clock_policy(task.get("task_metadata") or {}, task_type=str(task.get("type") or ""))
            if clock_policy is not None:
                clock_note = send_clock.render_clock_note(
                    clock_policy, datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
                )
                if clock_note:
                    msgs.append({"role": "user", "content": clock_note})
            results[mode] = json.dumps({"messages": sent(msgs), "tools": schemas}, ensure_ascii=False, sort_keys=True)
    return results

print(json.dumps(measure(pathlib.Path(sys.argv[2]).resolve())))
'''


def _isolated_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in _PASS_THROUGH_ENV if k in os.environ}
    env.update(_OFFLINE_GIT)
    env.update({"LC_ALL": "C", "LANG": "C", "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
    return env


def _measure_tree(tree_dir: pathlib.Path, label: str) -> dict[str, str] | None:
    try:
        # The measured revision can cache SQLite handles until interpreter exit. Only then can Windows remove its data.
        with tempfile.TemporaryDirectory(prefix="ob-first-req-", suffix=".noindex") as profile:
            done = subprocess.run(
                [sys.executable, "-I", "-B", "-c", _MEASURE_SCRIPT, str(tree_dir), profile],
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
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        raise UnmeasuredText(f"{label}: unexpected first-request payload: {str(data)[:200]}")
    # The two folders' random names and the clock's digits are this reading's own; replaced, they keep the text's length.
    names = [pathlib.Path(profile).name, tree_dir.parent.name]
    return {mode: re.sub(r"\d", "0", functools.reduce(lambda text, name: text.replace(name, "-" * len(name)), names, text))
            for mode, text in data.items()}


# What no request reads stays out of both folders: the trees beside the product, and the books' pictures and pages.
_UNREAD = ("tests/", "site/", "android/", "packaging/", "devtools/", ".github/", "assets/", "web/", "scripts/", "notebooks/",
           "ouroboros/mermaid_env/", "docs/assets/", "docs/llm-rating/", "docs/ui/", "docs/examples/", "docs/fonts/")


def _unread(name: str) -> bool:
    return f"{name}/".startswith(_UNREAD) and name != "web/package.json"  # a version carrier the health block compares


def _unpack(repo: pathlib.Path, ref: str, folder: pathlib.Path) -> None:
    """``ref``, or the checkout as it stands when it is empty (uncommitted and new files too), into ``folder``."""
    def git(*args: str) -> bytes:
        done = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, timeout=60,
                              env={**os.environ, **_OFFLINE_GIT})
        if done.returncode != 0:
            raise OSError((done.stderr.decode("utf-8", "replace").strip().splitlines() or [f"git {args[0]} failed"])[-1])
        return done.stdout

    if ref:
        listed = git("ls-tree", "-z", "--name-only", ref, "./", "web/package.json").decode("utf-8").split("\0")
        raw = git("archive", "--format=tar", ref, "--", *(name for name in listed if name and not _unread(name)))
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tar:
            safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tar.extractall(folder, members=[member for member in tar.getmembers() if not _unread(member.name)], **safe)
        return
    for name in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode("utf-8").split("\0"):
        if name and not _unread(name) and (repo / name).is_file():  # a deleted file may still be in the index
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo / name, folder / name)


@functools.lru_cache(maxsize=8)
def _revision_texts(repo: pathlib.Path, ref: str) -> dict[str, str] | None:
    with tempfile.TemporaryDirectory(prefix="ob-ratchet-", suffix=".noindex") as root:
        folder = pathlib.Path(root) / "repo"
        folder.mkdir()
        try:
            _unpack(repo, ref, folder)
        except (OSError, ValueError, tarfile.TarError, subprocess.SubprocessError) as exc:
            raise UnmeasuredText(f"{ref or 'working tree'}: could not be unpacked: {exc}") from exc
        return _measure_tree(folder, ref or "working tree")


def first_request_texts(repo: pathlib.Path, ref: str = "") -> dict[str, str] | None:
    """The first request by mode (``low``, ``max``, ``nano``) as the checkout stands or at ``ref``; ``None`` for a
    revision that has no such assembler, ``UnmeasuredText`` for one that has it and fails."""
    return _revision_texts(pathlib.Path(repo).resolve(), ref)


def request_parts(text: str) -> dict[str, int]:
    """The bytes of a measured request by its parts, which add up to it: each section of its messages by its heading, each
    tool by its name, and the JSON around them."""
    parts: collections.Counter = collections.Counter()
    request = json.loads(text)
    for message in request["messages"]:
        blocks = message["content"] if isinstance(message["content"], list) else [{"text": message["content"]}]
        for block in blocks:
            section = f"the {message['role']} message"
            for line in str(block.get("text", "")).splitlines(keepends=True):
                section = line.strip("# \n") if line.startswith(("# ", "## ")) else section
                parts[section] += len(line.encode("utf-8"))
    for tool in request["tools"]:
        described = tool.get("function") or tool
        parts[f"tool {described.get('name')}"] += len(json.dumps(tool, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return {**parts, "JSON": len(text.encode("utf-8")) - sum(parts.values())}


def first_difference(one: str, other: str) -> str:
    """Where two readings part, with the words around it; "" when they are the same text."""
    at = next((i for i, (a, b) in enumerate(zip(one, other)) if a != b), min(len(one), len(other)))
    return "" if one == other else f"{one[max(0, at - 60):at + 60]!r} / {other[max(0, at - 60):at + 60]!r}"
