"""PLE's single organizer model and task-side tools."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import hashlib
import importlib
import json
import mimetypes
import pkgutil
import posixpath
import re
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlsplit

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
# The kit's task server (container_mcp.py); vendor bytes stay unchanged.
TASK_MCP = Path(__file__).resolve().parent / "container_mcp.py"
# Folder under the task's workdir for the relay's exact copies of applications' embedded binary resources.
ATTACHMENTS = "mcp-attachments"
# Line ends of an event stream, as the MCP client splits them (httpx_sse: CRLF, CR or LF, nothing else).
_EOL = re.compile(r"\r\n|\r|\n")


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


class Relay(taskbridge.Relay):
    """A trial's relay: file mutations in order, and applications' binary results copied into the task.

    One write_file, edit_file or attachment copy runs at a time, held through its last acknowledgement even if
    the caller disconnects. When a task application's tools/call result carries an embedded binary resource (a
    ``resource`` part with a base64 ``blob``), exactly those bytes are written in the task container under a name
    of this trial's own, and a text part after the resource names that path. Only that result's message is
    re-encoded, its own parts unchanged and in order; every other reply, and every other event of a stream, passes
    through byte for byte. A resource's URI is never fetched. ``seal`` ends the trial's mutations before ``done``.
    """

    def __init__(self, session: taskbridge.Session):
        super().__init__(session)
        self._mutation = asyncio.Lock()
        self._sealed, self._unconfirmed = False, 0

    async def seal(self, wait: float | None = None) -> tuple[bool, int]:
        """Refuse new mutations, then wait up to ``wait`` seconds for every accepted one to end.

        Admission and queueing on the FIFO lock happen without an await between them, so taking the lock once
        after sealing passes every mutation accepted before it. ``ended`` is False while an accepted write is
        still awaiting its acknowledgement; ``unconfirmed`` counts the accepted writes that never came back
        confirmed, because the evaluator refused or failed one, its acknowledged size was not the one sent, or
        the trial was cancelled mid-write. A write that was merely in flight at sealing has ended by the time
        ``ended`` is True.
        """
        self._sealed = True
        try:
            return True, await asyncio.wait_for(self._drained(), wait)  # the lock is released even on a timeout
        except asyncio.TimeoutError:
            return False, self._unconfirmed

    async def _drained(self) -> int:
        async with self._mutation:
            return self._unconfirmed

    @contextlib.asynccontextmanager
    async def _mutating(self):
        if self._sealed:
            raise taskbridge.TaskError("the trial's answer is final; the relay accepts no further task-side writes")
        async with self._mutation:
            yield

    async def _route(self, method, path, query, headers, body):
        if method == "POST" and path == f"/{self.token}/edit_file":
            return await self._edit(body)
        if method == "POST" and path == f"/{self.token}/write_file":
            try:
                async with self._mutating():
                    try:
                        reply = await super()._route(method, path, query, headers, body)
                    except BaseException:  # an accepted write that did not come back confirmed
                        self._unconfirmed += 1
                        raise
                    if not _confirmed(reply):
                        self._unconfirmed += 1
                    return reply
            except taskbridge.TaskError as exc:  # only the seal's refusal: the kit's route answers its own
                return 200, {"Content-Type": "application/json"}, json.dumps({"ok": False, "error": str(exc)}).encode()
        return await super()._route(method, path, query, headers, body)

    async def _edit(self, body: bytes):
        try:
            fields = json.loads(body or b"{}")
        except ValueError:
            fields = None
        if not isinstance(fields, dict):
            return 400, {"Content-Type": "application/json"}, b'{"error": "the body is a JSON object"}'
        try:
            result = {"ok": True, "replaced": await self._replace(fields)}
        except taskbridge.TaskError as exc:
            result = {"ok": False, "error": str(exc)}
        return 200, {"Content-Type": "application/json"}, json.dumps(result).encode()

    async def _replace(self, fields: dict) -> int:
        path, old, new = fields.get("path"), fields.get("old_text"), fields.get("new_text")
        if not all(isinstance(value, str) for value in (path, old, new)):
            raise taskbridge.TaskError("edit_file: path, old_text and new_text are text")
        async with self._mutating():
            raw = await self.session.read_file(path)  # kit checks the evaluator's status and single-read bound
            try:
                current = raw.decode("utf-8")
            except UnicodeDecodeError:
                raise taskbridge.TaskError(f"edit_file: {path} is not UTF-8 text") from None
            count = current.count(old) if old else 0
            if count == 0:
                raise taskbridge.TaskError(f"old_text was not found in {path}")
            if count > 1 and not fields.get("replace_all"):
                raise taskbridge.TaskError(
                    f"old_text appears {count} times in {path}; give more context or set replace_all"
                )
            # The stdio tool submits a base64 write bounded by MAX_BODY. Do not build a larger replacement here.
            size = len(raw) + count * (len(new.encode()) - len(old.encode()))
            if 4 * ((size + 2) // 3) > taskbridge.MAX_BODY:
                raise taskbridge.TaskError("edited file exceeds the relay write limit")
            await self._write(path, current.replace(old, new))
            return count

    async def _write(self, path: str, data) -> int:
        """One task-side write of an accepted mutation; a refusal, failure or cancellation leaves it unconfirmed."""
        try:
            return await self.session.write_file(path, data)
        except BaseException:
            self._unconfirmed += 1
            raise

    async def _mcp(self, method, rest, query, headers, body):
        status, back, payload = await super()._mcp(method, rest, query, headers, body)
        calls = _tool_calls(body) if method == "POST" and status == 200 else set()
        if calls:
            app = unquote(rest.partition("/")[0])  # the server name, as the kit's relay resolves it
            kind = next((value for key, value in back.items() if key.lower() == "content-type"), "")
            payload = await _edited(payload, kind, lambda message: self._attach(app, calls, message)) or payload
        return status, back, payload

    async def _attach(self, app: str, calls: set, message: dict) -> bool:
        """Copy each embedded binary resource of one tools/call result into the task; True if notes were added."""
        result = message.get("result")
        content = result.get("content") if isinstance(result, dict) else None
        if _rpc_id(message.get("id")) not in calls or not isinstance(content, list):
            return False
        parts = []
        for part in content:
            parts.append(part)
            resource = part.get("resource") if isinstance(part, dict) and part.get("type") == "resource" else None
            if isinstance(resource, dict) and isinstance(resource.get("blob"), str):
                parts.append({"type": "text", "text": await self._copy(app, resource)})
        if len(parts) == len(content):
            return False
        result["content"] = parts
        return True

    async def _copy(self, app: str, resource: dict) -> str:
        """Write a blob's exact bytes at a name of this trial's own; the note says where, or why not."""
        what, path = "embedded resource above", ""
        reason = "invalid base64"
        try:
            data = base64.b64decode("".join(resource["blob"].split()), validate=True)  # as the native projection
            what += f" ({len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()})"
            reason = "the trial's answer was already final"
            async with self._mutating():
                reason = "could not prepare a task-side filename"
                path = self._name(app, resource)
                reason = "task-side write not confirmed"
                size = await self._write(path, data)
                if size != len(data):
                    self._unconfirmed += 1  # acknowledged, but not the bytes that were sent
                    reason = "task-side size did not match the attachment"
                    raise taskbridge.TaskError(reason)
        except taskbridge.Cancelled:
            raise
        except Exception:  # The app has already acted. Preserve its result; do not relay raw service diagnostics.
            where = f"; {path} may hold an incomplete copy" if path else ""
            return (f"[PLE relay] The {what} was not copied into the task container ({reason})"
                    f"{where}. The call itself completed: do not repeat it to obtain a copy.")
        return f"[PLE relay] The {what} is copied exactly into the task container: {path}"

    def _name(self, app: str, resource: dict) -> str:
        """Use a fresh random name: a refused read is not evidence that a name is free."""
        slug = re.sub(r"[^a-z0-9]+", "-", app.lower()).strip("-")[:32].rstrip("-") or "app"
        token = secrets.token_hex(16)
        return posixpath.join(self.session.workdir, ATTACHMENTS, f"{slug}-{token}{_suffix(resource)}")


def _rpc_id(value):
    """A JSON-RPC request id (text or an integer), else None."""
    return value if isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool)) else None


def _confirmed(reply) -> bool:
    """Whether the kit's ``write_file`` route answered a write the evaluator acknowledged.

    The kit answers its own refusals as a 200 body with ``ok`` false, and a 400 before any write was attempted.
    """
    status, _headers, payload = reply
    try:
        body = json.loads(payload)
    except ValueError:
        return False
    return status == 200 and isinstance(body, dict) and body.get("ok") is True


def _tool_calls(body: bytes) -> set:
    """The ids of the tools/call requests in an MCP POST body: one message or a batch."""
    try:
        sent = json.loads(body)
    except ValueError:
        return set()
    messages = sent if isinstance(sent, list) else [sent]
    return {_rpc_id(m.get("id")) for m in messages if isinstance(m, dict) and m.get("method") == "tools/call"} - {None}


def _suffix(resource: dict) -> str:
    """The extension of the resource URI's path, else of its media type, else .bin; nothing is fetched."""
    uri, media = resource.get("uri"), resource.get("mimeType")
    try:
        named = posixpath.splitext(urlsplit(uri).path)[1] if isinstance(uri, str) else ""
    except ValueError:
        named = ""
    typed = mimetypes.guess_extension(media.partition(";")[0].strip().lower(), strict=False) \
        if isinstance(media, str) else None
    return next((suffix for suffix in (named, typed) if suffix and re.fullmatch(r"\.[A-Za-z0-9]{1,12}", suffix)),
                ".bin")


def _json(value) -> str:
    return json.dumps(value, separators=(",", ":"))  # ASCII: a lone surrogate or a line separator stays escaped


async def _edit_all(value, edit) -> bool:
    """Apply ``edit`` to each JSON-RPC message of one message or a batch; True if any changed."""
    changed = False
    for message in value if isinstance(value, list) else [value]:
        if isinstance(message, dict) and await edit(message):
            changed = True
    return changed


async def _edited(payload: bytes, content_type: str, edit) -> bytes | None:
    """``payload`` with ``edit`` applied to its JSON-RPC messages, or None when none changed.

    A JSON reply is one message or a batch. An event stream carries one per ``message`` event, read as the MCP
    client reads it: lines end at CRLF, CR or LF and a blank line ends an event. Every event left unchanged, and
    an unfinished last event the client never dispatches, keeps its exact text.
    """
    media = content_type.partition(";")[0].strip().lower()
    try:
        text = payload.decode("utf-8")
        value = json.loads(text) if media == "application/json" else None
    except ValueError:
        return None
    if media == "application/json":
        return _json(value).encode() if await _edit_all(value, edit) else None
    if media != "text/event-stream":
        return None
    out, lines, start, changed = [], [], 0, False
    for end in _EOL.finditer(text):
        lines.append((text[start:end.start()], end.group()))
        start = end.end()
        if lines[-1][0]:
            continue
        event = await _edited_event(lines, edit)
        changed = changed or event is not None
        out.append("".join(line + eol for line, eol in lines) if event is None else event)
        lines = []
    out.append("".join(line + eol for line, eol in lines) + text[start:])
    return "".join(out).encode() if changed else None


async def _edited_event(lines: list, edit) -> str | None:
    """One complete event, its data edited, or None unless it is a ``message`` event whose message changed."""
    kind, data = "message", []
    for line, _ in lines:
        if not line or line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if name == "event":
            kind = value or "message"
        elif name == "data":
            data.append(value)
    try:
        message = json.loads("\n".join(data)) if kind == "message" and data else None
    except ValueError:
        return None
    if message is None or not await _edit_all(message, edit):
        return None
    out, placed = [], False
    for line, eol in lines:
        if line.partition(":")[0] != "data":
            out.append(line + eol)
        elif not placed:
            out.append(f"data: {_json(message)}{eol}")
            placed = True
    return "".join(out)


def mcp_servers(relay: taskbridge.Relay) -> list[dict]:
    """The container server's own tools and one row per task application, all reached through this relay."""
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
    timed = "timed " if session.deadline is not None else ""
    return (
        f"You are completing a {timed}PLE engineering task. "
        f"The input files and deliverables are in the evaluator's task container at {session.workdir}. "
        "Use the container MCP tools for shell and file access. Its shell starts in that directory "
        "on every call. The task MCP tools, finishing and your native helpers are your whole tool surface here; "
        "local file, shell and memory tools are withheld. Helpers you schedule inherit this surface: leave their "
        "write_surface unset and they call the same task MCP tools, while an acting helper could call one only "
        "if you named it in external_tool_grants. Only artifacts in the task container are graded."
        f"{app_instruction}\n"
        "Work offline from the task material and installed tools. Do not use external services, "
        "search for graders or reference answers, or leave background processes running. "
        "Application data and files are needed inside the task container. When an application returns a file "
        f"as an embedded binary resource, the relay copies its exact bytes under {ATTACHMENTS}/ in the task "
        "directory and adds a note after it with that container path and SHA-256; the native marker's own path "
        "is a service copy you cannot open. Do not repeat a command that already had its effect just to obtain a "
        "copy: if the note reports a failed copy, use the application's own export into the task container. "
        "In your final message summarize what you produced and give the container paths.\n\n"
        "Task instruction (verbatim)\n\n"
        f"{session.instruction}"
    )
