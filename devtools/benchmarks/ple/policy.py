"""PLE's single organizer model and task-side tools."""

from __future__ import annotations

import functools
import hashlib
import importlib
import pkgutil
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .vendor import taskbridge

# google-research/ple kit/models.py at the pinned kit revision documented in README.md.
MODELS = {
    "claude-opus-5-5": "max",
    "gemini-4-argon": "high",
    "gemini-4-carbon": "high",
    "gemini-4-neon": "high",
    "gemini-4-hydrogen": "high",
    "gemini-3.8-flash": "high",
    "gemini-3.1-pro-preview": "high",
    "gpt-oss-120b": "high",
    "glm-5.2": "max",
    "gemma-4-26b": "high",
    "llama-4-maverick": "high",
}
DEFAULT_MODEL = "claude-opus-5-5"
EFFORTS = ("low", "medium", "high", "xhigh", "max")

# The work's whole first-party tool surface, for the root and every helper it schedules: finish, fold its own
# transcript, find and call catalog tools, and coordinate its native helpers. Task files, commands and
# applications are reached only as the task MCP servers' tools (standing, or through call_tool). Every other
# registered built-in is withheld (``withheld_tools``), so no local file, data, memory, shell, web, messaging
# or review-request tool can read the trial's serving settings or act outside the task. call_mcp_tool stays
# because withholding that legacy door withholds call_tool too. Required result review and Safety are
# host organs, not tools of the work, and still run.
WORK_TOOLS = frozenset({
    "finish_task", "compact_context", "list_available_tools", "enable_tools", "call_tool", "call_mcp_tool",
    "schedule_subagent", "wait_task", "wait_tasks", "get_task_result", "peek_task", "cancel_task",
    "discard_child_result", "forward_to_worker", "await_messages", "tree_note", "tree_read",
})
# The bundled skills that register model tools; a trial turns them off before admission.
HOST_SKILLS = ("unix_computer_use", "windows_computer_use", "ui_look")
# The kit's task server behind one file lock per trial (container_mcp.py); vendor bytes stay unchanged.
TASK_MCP = Path(__file__).resolve().parent / "container_mcp.py"


@dataclass(frozen=True)
class Model:
    name: str
    base_url: str = field(repr=False)
    key: str = field(repr=False)
    effort: str

    @classmethod
    def from_env(cls, env, *, declared_model: str) -> Model:
        name = env.get("MODEL_NAME", "")
        if name not in MODELS or env.get("MODEL_API") != f"google-cloud/{name}" or name != declared_model:
            raise ValueError("MODEL_API and MODEL_NAME must match the entry's Google-sponsored model")
        url = env.get("MODEL_BASE_URL", "")
        try:
            base = urlsplit(url)
            valid = (
                url == url.strip() and base.scheme in {"http", "https"} and base.hostname
                and not (base.username or base.password or base.query or base.fragment)
                and base.path.rstrip("/").endswith("/v1")
            )
            base.port  # Reject an invalid port even though dispatch does not need it here.
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("MODEL_BASE_URL must be a Chat Completions base ending in /v1")
        key = env.get("MODEL_API_KEY", "")
        if not key.strip():
            raise ValueError("MODEL_API_KEY is required")
        effort = env.get("PLE_EFFORT", MODELS[name])
        if effort not in EFFORTS:
            raise ValueError("PLE_EFFORT must be low, medium, high, xhigh or max")
        return cls(name, url.rstrip("/"), key, effort)

    @property
    def route(self) -> str:
        return f"openai-compatible::{self.name}"


@functools.cache
def withheld_tools() -> tuple[str, ...]:
    """Every registered built-in outside ``WORK_TOOLS``, for the task contract's ``disabled_tools``.

    This is the core's own way to hold a positive set (``review_native_episode.inspection_registry``): the
    contract withholds the complement, schemas and dispatch both refuse it, and every helper inherits it
    through the parent contract. The catalog is read the way the trial server loads it, from the same
    source and interpreter, but a module that does not import here fails the trial instead of leaving its
    tools callable there.
    """
    import ouroboros.tools as package

    names = set()
    for module in pkgutil.iter_modules(package.__path__):
        if module.name.startswith("_") or module.name == "registry":
            continue
        tools = getattr(importlib.import_module(f"{package.__name__}.{module.name}"), "get_tools", None)
        names.update(str(entry.name) for entry in (tools() if tools else ()))
    if not WORK_TOOLS <= names:
        raise RuntimeError("the PLE tool surface names a tool this runtime does not register")
    return tuple(sorted(names - WORK_TOOLS))


def world_id(name: str) -> str:
    """Stable MCP id, within the runtime's 24-character cap."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "server"
    if slug == name and len(slug) <= 22:
        return f"w_{slug}"
    digest = hashlib.sha256(name.encode()).hexdigest()[:8]
    return f"w_{slug[:13].rstrip('_')}_{digest}"


def mcp_servers(relay: taskbridge.Relay, trial: Path) -> list[dict]:
    """``trial`` is the trial's private directory: it holds the container server's file lock, which its own
    processes share and no other trial does."""
    rows = [{
        "id": "container",
        "name": "PLE task container",
        "enabled": True,
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-I", "-B", str(TASK_MCP), str(trial / "container-files.lock")],
        "env": {"TASK_RELAY_URL": relay.url, "TASK_WORKDIR": relay.session.workdir},
        "schemas_at_start": True,
    }]
    seen = set()
    for server in relay.session.mcp_servers:
        name = server.get("name")
        if not isinstance(name, str) or not name or name in seen:
            raise taskbridge.TaskError("invalid or duplicate task MCP server name")
        seen.add(name)
        rows.append({
            "id": world_id(name), "name": f"PLE task app: {name}", "enabled": True,
            "transport": "streamable_http", "url": relay.mcp_url(name),
        })
    return rows


def description(session: taskbridge.Session, servers: list[dict]) -> str:
    apps = ", ".join(f'{row["id"]} ({row["name"]})' for row in servers[1:])
    app_instruction = f" Task application MCP servers are available as {apps}." if apps else ""
    return (
        "You are completing a timed PLE engineering task. "
        f"The input files and deliverables are in the evaluator's task container at {session.workdir}. "
        "Use the container MCP tools for shell and file access. Its shell starts in that directory "
        "on every call. The task MCP tools, finishing and your native helpers are your whole tool surface here; "
        "local file, shell and memory tools are withheld. Helpers you schedule inherit this surface: leave their "
        "write_surface unset and they call the same task MCP tools, while an acting helper could call one only "
        "if you named it in external_tool_grants. Only artifacts in the task container are graded."
        f"{app_instruction}\n"
        "Work offline from the task material and installed tools. Do not use external services, "
        "search for graders or reference answers, or leave background processes running. "
        "Application data and files are needed inside the task container. If an application returns a result "
        "only as an embedded binary resource, the native marker points to a service copy you cannot open: use "
        "the application's own export into the task container or a text or table selection it offers, and do not "
        "repeat a command that already had its effect just to obtain the answer. "
        "In your final message summarize what you produced and give the container paths.\n\n"
        "Task instruction (verbatim)\n\n"
        f"{session.instruction}"
    )
