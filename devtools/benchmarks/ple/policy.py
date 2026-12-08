"""PLE's single organizer model and task-side tools."""

from __future__ import annotations

import hashlib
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

# Keep local read tools for native helper artifacts. The evaluator's network isolation
# enforces the outbound boundary even if the model attempts an indirect call.
DISABLED_TOOLS = (
    "web_search", "browse_page", "browser_action", "youtube_transcript", "github_read",
    "remote_mcp_sign_in", "skill_search", "submit_skill_to_hub", "skill_exec",
    "switch_model", "generate_image", "list_image_models", "recover_image",
    "delegate_start", "delegate_wait", "delegate_cancel", "delegate_answer",
    "delegate_message", "integrate_delegated_patch",
    "query_code", "query_data", "run_command", "run_script", "start_service", "service_status",
    "service_logs", "stop_service", "vcs_read", "github_write", "pr_merge", "vcs_pull_ff",
    "vcs_commit_reviewed", "commit_reviewed", "vcs_restore", "vcs_revert", "vcs_rollback",
    "write_file", "edit_text", "edit_batch", "apply_patch",
    "view_image", "analyze_screenshot", "vlm_query", "ocr_pdf", "extract_pdf_text",
    "extract_video_frames", "start_task", "move_to_project", "close_project", "manage_project_folder",
    "schedule_followup", "manage_schedules", "send_user_message", "send_photo", "send_video",
    "send_file", "send_links", "show_card", "escalate", "request_restart", "promote_to_stable",
    "prepare_self_change", "toggle_consciousness", "toggle_evolution", "maintain_harness",
    "free_storage", "set_tool_timeout", "pin_ui_translation",
)
HOST_SKILLS = ("unix_computer_use", "windows_computer_use", "ui_look")
TASK_MCP = Path(__file__).resolve().parent / "vendor" / "task_mcp.py"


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


def world_id(name: str) -> str:
    """Stable MCP id, within the runtime's 24-character cap."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "server"
    if slug == name and len(slug) <= 22:
        return f"w_{slug}"
    digest = hashlib.sha256(name.encode()).hexdigest()[:8]
    return f"w_{slug[:13].rstrip('_')}_{digest}"


def mcp_servers(relay: taskbridge.Relay) -> list[dict]:
    rows = [{
        "id": "container",
        "name": "PLE task container",
        "enabled": True,
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-I", "-B", str(TASK_MCP)],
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
        "on every call. Native helper tasks can use the same MCP tools. "
        "Your local workspace is temporary scratch. Only artifacts in the task container are graded."
        f"{app_instruction}\n"
        "Work offline from the task material and installed tools. Do not use external services, "
        "search for graders or reference answers, or leave background processes running. "
        "In your final message summarize what you produced and give the container paths.\n\n"
        "Task instruction (verbatim)\n\n"
        f"{session.instruction}"
    )
