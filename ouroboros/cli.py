"""Command-line entrypoint for source and packaged runs."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from typing import Any, Dict, Iterable, Iterator, List, Optional

from ouroboros.loopback_http import open_url
from ouroboros.utils import json_dumps_utf8


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
_COMPACT_STATE = "/api/state?view=compact"


class CLIError(RuntimeError):
    pass


class PatchCLIError(CLIError):
    pass


class TaskTimeoutCLIError(CLIError):
    pass


class ConnectionCLIError(CLIError):
    pass


class StreamInterruptedCLIError(ConnectionCLIError):
    """An answered event stream that broke off: a read timeout, reset or truncated response."""


def _read_http_error(exc: urllib.error.HTTPError, base_url: str) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace")
    except (http.client.HTTPException, TimeoutError, ConnectionError, OSError) as read_exc:
        err = StreamInterruptedCLIError(
            f"HTTP {exc.code} response from Ouroboros server at {base_url} was interrupted: {read_exc}"
        )
        err.status_code = exc.code  # type: ignore[attr-defined]
        raise err from read_exc


def _http_error(exc: urllib.error.HTTPError, base_url: str) -> CLIError:
    raw = _read_http_error(exc, base_url)
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = None
    payload = parsed if isinstance(parsed, dict) else None
    err = CLIError(f"HTTP {exc.code}: {(payload or {}).get('error') or raw or str(exc)}")
    err.status_code = exc.code  # type: ignore[attr-defined]
    err.payload = payload  # type: ignore[attr-defined]
    return err


class OuroborosHTTPClient:
    started_here = False

    def __init__(self, base_url: str = "", timeout: float = 30.0):
        self.base_url = (base_url or _default_base_url()).rstrip("/")
        self.timeout = timeout

    def request(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> Any:
        data = None
        headers = {"Accept": "application/json"}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=headers,
            method=method.upper(),
        )
        try:
            with open_url(req, timeout=self.timeout if timeout is None else timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise _http_error(exc, self.base_url) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (http.client.HTTPException, TimeoutError, ConnectionResetError, BrokenPipeError)):
                raise StreamInterruptedCLIError(
                    f"response from Ouroboros server at {self.base_url} was interrupted: {exc.reason}"
                ) from exc
            raise ConnectionCLIError(f"cannot reach Ouroboros server at {self.base_url}: {exc}") from exc
        except (http.client.HTTPException, TimeoutError, ConnectionError, OSError) as exc:
            raise StreamInterruptedCLIError(
                f"response from Ouroboros server at {self.base_url} was interrupted: {exc}"
            ) from exc
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw

    def get_bytes(self, path: str, *, verify_only: Optional[dict] = None) -> bytes:
        req = urllib.request.Request(self.base_url + path, method="HEAD" if verify_only else "GET",
                                     headers={"Accept": "application/octet-stream"})
        try:
            with open_url(req, timeout=self.timeout) as resp:
                if verify_only:
                    if (resp.headers.get("x-ouroboros-artifact-sha256") != verify_only["sha256"]
                            or resp.headers.get("Content-Length") != str(verify_only["size"])):
                        raise PatchCLIError(f"{path} does not match its recorded capture identity")
                    return b""
                return resp.read()
        except urllib.error.HTTPError as exc:
            raise _http_error(exc, self.base_url) from exc
        except urllib.error.URLError as exc:
            raise ConnectionCLIError(f"cannot download from Ouroboros server at {self.base_url}: {exc}") from exc
        except (http.client.HTTPException, OSError) as exc:
            raise StreamInterruptedCLIError(
                f"download from Ouroboros server at {self.base_url} broke off: {str(exc) or type(exc).__name__}") from exc

    def stream_sse(self, path: str, timeout: float = 120.0, *, body: Optional[dict] = None) -> Iterator[Dict[str, Any]]:
        headers = {"Accept": "text/event-stream"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base_url + path, headers=headers,
            data=json.dumps(body).encode("utf-8") if body is not None else None,
            method="POST" if body is not None else "GET")
        try:
            with open_url(req, timeout=timeout) as resp:
                yield from _parse_sse_lines(resp)
        except urllib.error.HTTPError as exc:
            raise _http_error(exc, self.base_url) from exc
        except urllib.error.URLError as exc:
            raise ConnectionCLIError(f"cannot stream from Ouroboros server at {self.base_url}: {exc}") from exc
        except (TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            raise StreamInterruptedCLIError(
                f"stream from Ouroboros server at {self.base_url} broke off: {str(exc) or type(exc).__name__}") from exc


def _interactive_command(args: argparse.Namespace) -> int:
    from ouroboros.cli_rooms import endpoint, named_url, safe_text

    if not _terminal_available():
        raise CLIError("interactive mode needs a terminal; scripts use the one-shot commands (ouroboros --help)")
    try:
        if url := named_url(args):
            endpoint(url)
    except ValueError as exc:
        raise CLIError(safe_text(exc)) from None
    from ouroboros.cli_interactive import run

    try:
        return run(args)
    except KeyboardInterrupt:
        return 130


def _server_command(args: argparse.Namespace) -> int:
    from ouroboros.launch_roots import own_folder, own_server, packaged_body, same_location

    old_argv = sys.argv[:]
    script, host = own_folder() / "server.py", (args.host or "").strip()  # the file ``own_server`` runs
    by_path = [str(script), *([f"--host={host}"] if host else []), *([f"--port={args.port}"] if args.port else [])]
    reexec_argv: list[str] = []
    try:
        import __main__

        # Preserve module-mode launches. When started via `python -m
        # ouroboros.cli server`, sys.argv[0] is the cli.py path (ends with
        # .py), so the old check re-exec'd a BARE SCRIPT (`python cli.py
        # server`) — which puts ouroboros/ (not the repo root) on sys.path[0]
        # and breaks every `from ouroboros...` import, so the self-restart
        # fails. __main__.__spec__.name carries the real `-m` module name.
        spec_name = getattr(getattr(__main__, "__spec__", None), "name", "") or ""
        if packaged_body():  # `-m` would load the checkout an installed command may be started from
            reexec_argv = by_path
        elif spec_name.startswith("ouroboros"):
            reexec_argv = ["-m", spec_name, *old_argv[1:]]
        elif str(old_argv[0]).endswith(".py"):
            reexec_argv = old_argv
        else:
            reexec_argv = ["-m", "ouroboros.cli", *old_argv[1:]]
        os.environ["OUROBOROS_SERVER_REEXEC_ARGV_JSON"] = json.dumps(reexec_argv)
    except Exception:
        reexec_argv = []
    if args.host:
        os.environ["OUROBOROS_SERVER_HOST"] = args.host
    if args.port:
        os.environ["OUROBOROS_SERVER_PORT"] = str(args.port)
    server = own_server()
    from ouroboros.server_entrypoint import CliResetReplay, cli_reset_scope

    replay = None
    if ((reexec_argv == by_path or reexec_argv[:2] == ["-m", "ouroboros.cli"])
            and script.is_file() and same_location(script, getattr(server, "__file__", ""))):
        replay = CliResetReplay(tuple(reexec_argv), tuple(by_path), host)
    with cli_reset_scope(replay):
        try:
            sys.argv = [old_argv[0]]
            return server.executable_main()
        finally:
            sys.argv = old_argv


def _status_command(args: argparse.Namespace) -> int:
    client = _client(args)
    health = client.request("GET", "/api/health")
    state = client.request("GET", "/api/state" if args.json else _COMPACT_STATE)
    if args.json:
        _print_json({"health": health, "state": state})
        return 0
    print(f"Ouroboros {health.get('version', '?')} at {client.base_url}")
    print(f"branch={state.get('branch', '?')} sha={state.get('sha', '?')} worker_slots={state.get('workers_alive', 0)}/{state.get('workers_total', 0)} (project pool and conversation lane; inline carriers may be thread-backed)")
    print(f"pending={state.get('pending_count', 0)} running={state.get('running_count', 0)} runtime_mode={state.get('runtime_mode', '?')}")
    return 0


def _resolve_prompt(args: argparse.Namespace) -> str:
    """Positional prompt XOR ``--prompt-file`` (C5 E2BIG hygiene).

    A benchmark-scale prompt on argv risks the kernel's exec limits, so bulk
    prompts travel as a file — or stdin via ``--prompt-file -`` — and the two
    transports are exclusive so a stray positional word can never silently
    shadow (or be shadowed by) the file.
    """
    positional = " ".join(args.prompt).strip()
    prompt_file = str(getattr(args, "prompt_file", "") or "")
    if prompt_file and positional:
        raise CLIError("pass the prompt either positionally or via --prompt-file, not both")
    if prompt_file:
        if prompt_file == "-":
            return sys.stdin.read().strip()
        try:
            return _own_file(prompt_file, "--prompt-file").read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise CLIError(f"--prompt-file {prompt_file!r} is unreadable: {exc}")
    return positional


def _effort_field(args: argparse.Namespace) -> Dict[str, str]:
    """``--reasoning-effort`` as a body field: absent = the Task default; a supplied
    value is checked against the effort scale before any client or server contact."""
    raw = getattr(args, "reasoning_effort", None)
    if raw is None:
        return {}
    from ouroboros.settings_scales import requested_effort

    try:
        return {"reasoning_effort": requested_effort(raw)}
    except ValueError as exc:
        raise CLIError(f"--reasoning-effort: {exc}")


def _source_run_path(value: str) -> str:
    from ouroboros.launch_roots import bind_caller_path

    # Like task admission, trim outer whitespace; don't collapse symlink-sensitive components.
    return str(bind_caller_path(pathlib.Path(value.strip()).expanduser())) if value.strip() else value


def _run_command(args: argparse.Namespace) -> int:
    prompt = _resolve_prompt(args)
    if not prompt:
        raise CLIError("run requires a prompt")
    if str(args.delegation_role or "root").strip().lower() != "root":
        raise CLIError("delegation_role=subagent is only allowed through the internal schedule_subagent tool")
    effort = _effort_field(args)
    execution_timeout = float(getattr(args, "execution_timeout", 0) or 0)
    if not math.isfinite(execution_timeout) or execution_timeout < 0:
        raise CLIError("--execution-timeout must be finite and non-negative (0 adds no limit)")
    user_metadata: Dict[str, Any] = {}
    raw_metadata = str(getattr(args, "task_metadata_json", "") or "").strip()
    if raw_metadata:
        try:
            parsed_metadata = json.loads(raw_metadata)
        except json.JSONDecodeError as exc:
            raise CLIError(f"--task-metadata-json is not valid JSON: {exc}")
        if not isinstance(parsed_metadata, dict):
            raise CLIError("--task-metadata-json must be a JSON object")
        user_metadata = parsed_metadata
    patch_out = _own_file(args.patch_out, "--patch-out") if args.patch_out else None
    result_json_out = _own_file(args.result_json_out, "--result-json-out") if args.result_json_out else None
    client = _client(args, start=args.start)
    attachments = [{"path": p} for p in args.attach]
    workspace = args.workspace or ""
    task_client = client
    if (workspace or attachments) and os.environ.get("OUROBOROS_PACKAGED_CLI") != "1":
        from ouroboros.cli_rooms import local_owner_client

        # Bind and send on the same checked transport. A health answer, launch handle or port hint
        # alone cannot authorize adding the caller's absolute paths to the request.
        if local := local_owner_client(client.base_url, allow_localhost=True):
            task_client = local
            if client.base_url != local.base_url:
                client = OuroborosHTTPClient(local.base_url)
            workspace = _source_run_path(workspace)
            attachments = [{"path": _source_run_path(item["path"])} for item in attachments]
        elif getattr(client, "started_here", False) and any(
                value.strip() and not pathlib.Path(value.strip()).is_absolute() for value in (workspace, *args.attach)):
            raise CLIError("Could not verify the newly started server for caller-relative paths. Use absolute "
                           "paths for --workspace and --attach; no task was sent.")
    disabled_tools = [part.strip() for raw in args.disable_tools or [] for part in str(raw or "").split(",") if part.strip()]
    body = {
        "description": prompt,
        "title": getattr(args, "title", "") or "",
        "workspace_root": workspace,
        "workspace_mode": "external" if args.workspace else "",
        "project_id": getattr(args, "project_id", "") or "",
        "memory_mode": args.memory_mode or ("forked" if args.workspace else "shared"),
        "attachments": attachments,
        "actor_id": args.actor_id,
        # Host-owned service keys are spread LAST so --task-metadata-json can
        # never forge delegation_role/source (subagent forgery stays blocked).
        "metadata": {**user_metadata, "delegation_role": args.delegation_role, "source": "cli"},
        "source": "cli",
        **effort,
    }
    if disabled_tools:
        body["disabled_tools"] = list(dict.fromkeys(disabled_tools))
    if float(args.timeout or 0) > 0:
        body["timeout_sec"] = float(args.timeout or 0)
    if execution_timeout > 0:
        body["execution_timeout_sec"] = execution_timeout
    created = task_client.request("POST", "/api/tasks", body)
    task_id = str(created.get("task_id") or "")
    if not task_id:
        raise CLIError(f"task creation did not return task_id: {created}")
    from ouroboros.cli_receipts import NOT_ATTACHED, rejected_files
    if rejected := rejected_files(created):
        print(NOT_ATTACHED + ", ".join(rejected), file=sys.stderr)
    if args.jsonl and (args.detach or args.no_stream):
        print(json_dumps_utf8({"type": "task_created", "task_id": task_id, "data": created}, ensure_ascii=False))
    elif args.detach:
        print(task_id)
    if args.detach:
        return 0
    wait_timeout = _deadline_wait_timeout(float(args.timeout or 0))
    try:
        if args.no_stream:
            result = _wait_task(client, task_id, timeout_sec=wait_timeout)
        else:
            _watch_task(client, task_id, jsonl=args.jsonl, quiet=args.quiet, timeout_sec=wait_timeout)
            result = client.request("GET", f"/api/tasks/{urllib.parse.quote(task_id)}")
    except (CLIError, KeyboardInterrupt) as exc:
        exc.task_id = task_id  # type: ignore[attr-defined]
        raise
    if args.jsonl or result_json_out:  # these two show the cost; an answer does not wait for it
        result = _await_cost_finality(client, task_id, result)
    exit_code = 0 if _is_terminal_success(result) else 1
    if not args.jsonl:
        from ouroboros.task_finalization import provider_terminal_body, terminal_notice_text

        if notice := terminal_notice_text(result):
            print(provider_terminal_body("", notice), file=sys.stderr)
    undelivered: List[str] = []

    def deliver(step, *given, **options):
        """One delivery: a failure is named at the end and hides neither the answer nor the other files."""
        try:
            return step(*given, **options)
        except (CLIError, OSError, ValueError) as exc:  # a path one can copy: Python's text doubles its backslashes
            undelivered.append(f"{exc.strerror}: {exc.filename}" if getattr(exc, "filename", None) else str(exc))

    patch = None
    if patch_out or (args.patch and not args.jsonl):
        patch = deliver(_patch_bytes_from_result, client, task_id, result, strict=True)
    if patch_out and patch is not None:
        deliver(patch_out.write_bytes, patch)
    if result_json_out:
        deliver(result_json_out.write_text, json_dumps_utf8(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.jsonl:
        print(json_dumps_utf8({"type": "final", "task_id": task_id, "result": result}, ensure_ascii=False))
    elif not args.patch:
        print(str(result.get("result") or ""))
    elif patch is not None:
        sys.stdout.buffer.write(patch if patch.endswith(b"\n") else patch + b"\n")  # its files may be in any encoding
        sys.stdout.flush()
    from ouroboros.cli_rooms import safe_text
    from ouroboros.workspace_patch_rules import left_out_line
    if not args.jsonl and (left_out := left_out_line(result)):
        print(safe_text(left_out) + ". These files are still in the folder.", file=sys.stderr)
    for problem in undelivered:
        print(f"error: {problem} (task {task_id})", file=sys.stderr)
    return 1 if undelivered else exit_code


def _tasks_list_command(args: argparse.Namespace) -> int:
    query = f"?limit={int(args.limit)}"
    if args.status:
        query += "&status=" + urllib.parse.quote(args.status)
    _print_json(_client(args).request("GET", "/api/tasks" + query))
    return 0


def _tasks_show_command(args: argparse.Namespace) -> int:
    _print_json(_client(args).request("GET", f"/api/tasks/{urllib.parse.quote(args.task_id)}"))
    return 0


def _tasks_cancel_command(args: argparse.Namespace) -> int:
    data = _client(args).request("POST", f"/api/tasks/{urllib.parse.quote(args.task_id)}/cancel", {})
    _print_json(data)
    return 0 if data.get("ok") else 1


def _tasks_watch_command(args: argparse.Namespace) -> int:
    _watch_task(_client(args), args.task_id, jsonl=args.jsonl, quiet=False, timeout_sec=0)
    return 0


# A note's flags and the request field each one fills (``origin.<key>`` fills the note's return address;
# ``--text-file`` the text itself, from a UTF-8 file or stdin, so no shell or ``cmd.exe`` parses its words).
# ``--workspace-hex`` is ``--workspace`` as the hex of its UTF-8 (an absolute folder in words every shell, ``cmd.exe``
# included, reads alike); ``--installation`` (or ``-hex``) names no field: it is the data folder of the one Ouroboros
# that must receive the note (``_note_destination``).
NOTE_FLAGS = {"--from-agent": "label", "--project": "project_id", "--workspace": "workspace_path",
              "--idempotency-key": "idempotency_key", "--origin-program": "origin.program",
              "--origin-session": "origin.session_id", "--correlation-id": "origin.correlation_id",
              "--origin-hop": "origin.hop", "--text-file": "text_file", "--workspace-hex": "workspace_hex",
              "--installation": "installation", "--installation-hex": "installation_hex"}


def _note_flags(tokens: List[str]) -> tuple[Dict[str, List[str]], List[str]]:
    """Pull exact note flags (``NOTE_FLAGS``) out of the words before ``--``.

    ``argparse.REMAINDER`` keeps a flag placed after the text as a word; parsing it here means an
    option-order mistake names the agent instead of becoming the owner's words. The separator
    and words after it never enter this scan.
    """
    found: Dict[str, List[str]] = {}
    rest: List[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        flag = token.split("=", 1)[0]
        if flag in NOTE_FLAGS and "=" in token:
            found.setdefault(flag, []).append(token.split("=", 1)[1])
        elif token in NOTE_FLAGS:
            index += 1
            if index >= len(tokens) or tokens[index].split("=", 1)[0] in NOTE_FLAGS:
                raise CLIError(f"{token} needs a value (flags go before the text, then --)")
            found.setdefault(token, []).append(tokens[index])
        else:
            rest.append(token)
        index += 1
    return found, rest


def _chat_send_command(args: argparse.Namespace) -> int:
    words = list(args.text)
    if "--" in words:
        split = words.index("--")
        head, tail = words[:split], words[split + 1:]
    else:
        head, tail = words, []
    flags, head = _note_flags(head)
    for flag, field in NOTE_FLAGS.items():
        given = getattr(args, "from_agent" if field == "label" else field.replace(".", "_"), None) or []
        flags[flag] = list(given) + flags.get(flag, [])
    if any(len(values) > 1 for values in flags.values()):
        raise CLIError("a note flag was given twice; give each once, before the text")
    labels = flags.pop("--from-agent")
    if not labels:
        if any(flags.values()):
            raise CLIError(f"{', '.join(f for f, v in flags.items() if v)} need --from-agent; nothing was sent")
        # The owner's own words, exactly as typed: a `--` the text contains is no separator here and stays in it.
        text = " ".join(args.text).strip()
        if not text:
            raise CLIError("chat send requires text")
        _print_json(_client(args).request("POST", "/api/command", {"cmd": text}))
        print("Recorded as the owner's own words. A program signs its note: chat send --from-agent LABEL.", file=sys.stderr)
        return 0
    label = labels[0]
    if not label.strip():
        raise CLIError("--from-agent needs a non-empty label")
    # An agent's note: literal text (each word's own whitespace kept, no strip), never retried as a
    # command, so a host that refuses it can never record it as the owner's words.
    text = " ".join(head + tail)
    workspace = _one_path(flags, "--workspace", "--workspace-hex")
    installation = _one_path(flags, "--installation", "--installation-hex")
    files = flags.pop("--text-file")
    if files:
        if text:
            raise CLIError("give the note's text after -- or with --text-file, not both; nothing was sent")
        text = _note_text_file(files[0])
    if not text.strip():
        raise CLIError("chat send requires text")
    body: Dict[str, Any] = {"text": text, "author": {"kind": "agent", "label": label}}
    if workspace:
        body["workspace_path"] = str(pathlib.Path(_from_caller(*workspace)).absolute())
    elif not flags["--project"] and not flags["--correlation-id"] and (folder := _caller_folder()):
        # A first note without a room goes where its agent works (its folder's open Project, else Main); a note that
        # answers a letter (``--correlation-id``) keeps the room its recipe names, Main when it names none.
        body["workspace_path"] = folder
    for flag, values in flags.items():
        if values:
            field = NOTE_FLAGS[flag]
            if field.startswith("origin."):
                body.setdefault("origin", {})[field[len("origin."):]] = values[0]
            else:
                body[field] = values[0]
    client = _note_destination(args, installation) if installation else _client(args)
    data = client.request("POST", "/api/command", body)
    if not (isinstance(data, dict) and data.get("accepted") is True and data.get("row_address")
            and isinstance(data.get("author"), dict) and data["author"].get("kind") == "agent"):
        raise CLIError("this Ouroboros did not acknowledge the agent note (it may predate agent notes); "
                       "acceptance is unconfirmed and it was not resent as the owner's words")
    _print_json(data)
    return 0


def _one_path(flags: Dict[str, List[str]], plain: str, encoded: str) -> Optional[tuple[str, str]]:
    """``(path, flag)`` from a path flag or its UTF-8 hex twin (popped from ``flags``); an encoded one must be
    absolute, since it exists for a caller that has no folder to be relative to."""
    given, hexed = flags.pop(plain), flags.pop(encoded)
    if given and hexed:
        raise CLIError(f"give {plain} or {encoded}, not both; nothing was sent")
    if given:
        return given[0], plain
    if not hexed:
        return None
    try:
        path = bytes.fromhex(hexed[0]).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        raise CLIError(f"{encoded} is not the hex of a UTF-8 path; nothing was sent") from None
    if not os.path.isabs(path):
        raise CLIError(f"{encoded} must name an absolute path; nothing was sent")
    return path, encoded


def _note_destination(args: argparse.Namespace, named: tuple[str, str]) -> Any:
    """The one Ouroboros whose data folder a note names: that folder's live ``main`` binding, reached the way
    ``ouroboros link`` reaches its own server (``cli_local_http``: literal ``127.0.0.1``, no proxy, no redirect, on
    Windows the connection accepted by the recorded process). The calling shell's defaults (``OUROBOROS_URL``, its
    port file, its app root) never stand in, and ``--url`` is not combined with it, so a letter's return address
    cannot reach another installation; with no such binding nothing is sent."""
    from ouroboros import cli_local_http

    if (getattr(args, "url", "") or "").strip():
        raise CLIError(f"{named[1]} chooses its own server; give it or --url, not both; nothing was sent")
    root = pathlib.Path(os.path.abspath(_from_caller(*named)))
    try:
        binding = cli_local_http.main_binding(root)
        if binding.get("host") not in (cli_local_http.LOOPBACK, "0.0.0.0"):
            raise ConnectionCLIError("the main server did not bind IPv4 loopback")
        return cli_local_http.LocalOwnerClient(binding)
    except ConnectionCLIError as exc:
        raise CLIError(f"the Ouroboros of {root} is not reachable ({exc}); nothing was sent") from None


def _from_caller(value: str, flag: str) -> str:
    """A path as the shell that typed it meant it. The packaged command runs this CLI inside the managed
    repository and hands over the calling folder. Refuse anything that still needs an unknown folder or drive."""
    if os.environ.get("OUROBOROS_PACKAGED_CLI") != "1":
        return value

    caller = _caller_folder()
    path = os.path.join(caller, value)
    if not pathlib.Path(path).is_absolute():
        why = ("this app's command did not say which folder it was called from (an older app does not)"
               if not caller else "the calling folder does not resolve this path")
        raise CLIError(f"{flag} {value!r}: {why}; give an absolute path; nothing was sent")
    return path


def _caller_folder() -> str:
    """The folder the command was called from, ``""`` when that is not known: the packaged command's inner CLI runs in
    the managed repository and knows the caller's folder only when its outer command said it (``_from_caller``)."""
    if os.environ.get("OUROBOROS_PACKAGED_CLI") == "1":
        from ouroboros.packaged_cli import CALLER_DIR_ENV

        caller = os.environ.get(CALLER_DIR_ENV, "")
        return caller if pathlib.Path(caller).is_absolute() else ""
    try:
        return os.getcwd()
    except OSError:  # a folder removed under the shell
        return ""


def _own_file(path: str, flag: str) -> pathlib.Path:
    """A file this command itself reads or writes: a relative name belongs to the folder it was called from."""
    return pathlib.Path(_from_caller(os.path.expanduser(path), flag))


def _note_text_file(path: str) -> str:
    """A note's words from a UTF-8 file (``-``: stdin) exactly as written, a leading byte-order mark dropped."""
    try:
        data = sys.stdin.buffer.read() if path == "-" else _own_file(path, "--text-file").read_bytes()
        return data.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise CLIError(f"--text-file {path!r} is not readable UTF-8 text ({exc}); nothing was sent") from None


def _chat_history_command(args: argparse.Namespace) -> int:
    # `n_human` is the server's quota for conversation (non-progress) rows. An
    # omitted (or non-positive) --limit sends no quota so the server's own window
    # governs, the way the server already treats a non-positive legacy `limit`.
    query = f"?n_human={int(args.limit)}" if (args.limit or 0) > 0 else ""
    _print_json(_client(args).request("GET", f"/api/chat/history{query}"))
    return 0


_RECALL_OPTIONS = ("room_id", "voice", "order", "date_from", "date_to", "count", "offset", "snapshot")
# A search of every room reads the whole conversation until its word index is built: a transport bound long
# enough that the server's read decides, never the client's default wait.
RECALL_WAIT_SEC = 600


def _recall_command(args: argparse.Namespace) -> int:
    """``GET /api/recall`` on the server this command finds as ``chat send`` does; it never starts one."""
    pairs = [("row", args.row)] if args.row is not None else [("words", item) for item in args.words]
    pairs += [(name, str(getattr(args, name))) for name in _RECALL_OPTIONS if getattr(args, name) not in (None, "")]
    query = urllib.parse.urlencode(pairs, quote_via=urllib.parse.quote)
    _print_json(_client(args).request("GET", f"/api/recall?{query}", timeout=RECALL_WAIT_SEC))
    return 0


def _logs_tail_command(args: argparse.Namespace) -> int:
    query = f"?limit={int(args.limit)}"
    if args.task_id:
        query += "&task_id=" + urllib.parse.quote(args.task_id)
    data = _client(args).request("GET", f"/api/logs/{urllib.parse.quote(args.name)}{query}")
    if args.json:
        _print_json(data)
    else:
        for entry in data.get("entries", []):
            print(json_dumps_utf8(entry, ensure_ascii=False))
    return 0


def _log_row_identity(entry: Dict[str, Any]) -> tuple:
    """Content-identity dedupe marker for `logs follow` (P2 review fix).

    `_line` in /api/logs responses is window-relative since the bounded tail
    read: on a >512KB log the window shifts with every append, so a positional
    marker re-prints already-seen rows each poll (and can silently skip a new
    row that collides with a stale marker). Identity = source root + ts + a
    stable hash of the row with the positional fields stripped."""
    payload = {key: value for key, value in entry.items() if key not in ("_line", "_source_root")}
    digest = hashlib.sha256(
        json_dumps_utf8(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return (str(entry.get("_source_root") or ""), str(entry.get("ts") or ""), digest)


def _logs_follow_command(args: argparse.Namespace) -> int:
    seen = set()
    client = _client(args)
    while True:
        data = client.request("GET", f"/api/logs/{urllib.parse.quote(args.name)}?limit={int(args.limit)}")
        entries = list(data.get("entries") or [])
        for entry in entries:
            marker = _log_row_identity(entry)
            if marker in seen:
                continue
            seen.add(marker)
            print(json_dumps_utf8(entry, ensure_ascii=False), flush=True)
        time.sleep(max(0.5, float(args.interval)))


def _evolve_command(args: argparse.Namespace) -> int:
    client = _client(args)
    if args.evolve_command == "status":
        _print_json(client.request("GET", _COMPACT_STATE).get("evolution_state", {}))
    elif args.evolve_command == "start":
        # What the target server would refuse is refused here: its command answers before the refusal is known.
        state = client.request("GET", _COMPACT_STATE)
        runtime_mode, evolution = str(state.get("runtime_mode", "") or ""), state.get("evolution_state") or {}
        packaged = evolution.get("status") == "packaged_installation"
        if packaged or runtime_mode == "light":
            _print_json({"error": evolution.get("detail") if packaged else "evolution requires runtime_mode "
                         "'advanced', 'pro', or 'cyber_pro'; refused in 'light' mode", "runtime_mode": runtime_mode})
            return 1
        objective = " ".join(getattr(args, "objective", []) or []).strip()
        cmd = "/evolve on" + (f" {objective}" if objective else "")
        _print_json(client.request("POST", "/api/command", {"cmd": cmd}))
    elif args.evolve_command == "stop":
        _print_json(client.request("POST", "/api/command", {"cmd": "/evolve off"}))
    else:
        while True:
            _print_json(client.request("GET", _COMPACT_STATE).get("evolution_state", {}))
            time.sleep(max(1.0, float(args.interval)))
    return 0


def _schedule_command(args: argparse.Namespace) -> int:
    effort = _effort_field(args)  # only `add` has the flag; checked before the client exists
    client = _client(args)
    if args.schedule_command == "list":
        _print_json(client.request("GET", "/api/schedules"))
        return 0
    if args.schedule_command == "add":
        prompt = " ".join(args.prompt).strip() or args.name
        body = {"name": args.name, "description": prompt, "timezone": args.timezone or "", "until": args.until,
                "trigger": {"type": "cron", "expr": args.cron},
                "task": {"type": "task", "text": prompt, "description": prompt, **effort}}
        from ouroboros.schedule_contract import until_refusal  # an older core drops an end it does not know
        if args.until and (refusal := until_refusal(client.request)):
            raise CLIError(refusal)
        _print_json(client.request("POST", "/api/schedules", body))
        return 0
    if args.schedule_command == "remove":
        _print_json(client.request("DELETE", f"/api/schedules/{urllib.parse.quote(args.schedule_id)}"))
        return 0
    raise CLIError(f"unknown schedule command: {args.schedule_command}")


def _settings_get_command(args: argparse.Namespace) -> int:
    data = _client(args).request("GET", "/api/settings")
    if args.key:
        print(json.dumps(data.get(args.key), ensure_ascii=False))
    else:
        _print_json(data)
    return 0


def _show_settings_confirmation(preview: dict, token: str, prompt: str) -> int:
    _print_json(preview)
    print(f"{prompt} Repeat this command with --confirm {token}", file=sys.stderr)
    return 1


def _settings_set_command(args: argparse.Namespace) -> int:
    from ouroboros.search_sources import SOURCE_KEY, is_skill_source

    try:
        value = json.loads(args.value)
    except Exception:
        value = args.value
    key, confirmation = args.key, args.confirm
    if confirmation and key not in ("GITHUB_REPO", SOURCE_KEY):
        raise CLIError(f"--confirm belongs to settings set GITHUB_REPO or {SOURCE_KEY}")
    if key == "GITHUB_REPO":
        if value is not None and not isinstance(value, str):
            raise CLIError("GITHUB_REPO must be a repository name or empty.")
        body = ({"action": "connect", "target": value.strip(), "confirmation": confirmation}
                if value and value.strip() else {"action": "local_only"})
        answer = _client(args).request("POST", "/api/settings/github-origin", body)
        if answer.get("status") == "preview":
            return _show_settings_confirmation(answer, answer.get("confirmation"),
                "Not connected yet. Check the account, repository and visibility above.")
    else:
        client = _client(args)
        if key == SOURCE_KEY and isinstance(value, str) and is_skill_source(source_id := value.strip()):
            value = source_id
            preview = client.request("GET", f"/api/settings?websearch_preview=1&backend={urllib.parse.quote(source_id, safe='')}")
            source = preview.get("extension_source") if isinstance(preview, dict) else None
            status = source.get("status") if isinstance(source, dict) and source.get("id") == source_id else None
            if status == "unavailable":
                raise CLIError(source.get("reason") or "This web search source is unavailable.")
            if status not in ("ready", "needs_confirmation"):
                raise CLIError(f"This server did not confirm support for {source_id}. Update it or choose a built-in source.")
            if not source.get("recipient"):
                raise CLIError(f"This server did not confirm the recipient for {source_id}. Nothing was saved.")
            if status == "needs_confirmation":
                token = source.get("confirmation_token")
                if not isinstance(token, str) or not token.strip():
                    raise CLIError("The server preview supplied no confirmation token. Nothing was saved.")
                if not confirmation:
                    return _show_settings_confirmation(source, token,
                        "Not saved yet. Check the recipient above; confirmation covers its full configured address.")
        body = {key: value}
        if confirmation:
            body["websearch_confirmation_token"] = confirmation
        answer = client.request("POST", "/api/settings", body)
    _print_json(answer)
    return 0


def _owner_runtime_mode_command(args: argparse.Namespace) -> int:
    _print_json(_client(args).request("POST", "/api/owner/runtime-mode", {"mode": args.mode}))
    return 0


def _owner_context_mode_command(args: argparse.Namespace) -> int:
    _print_json(_client(args).request("POST", "/api/owner/context-mode", {"mode": args.mode}))
    return 0


def _owner_auto_grant_command(args: argparse.Namespace) -> int:
    _print_json(_client(args).request("POST", "/api/owner/auto-grant", {"enabled": args.enabled == "on"}))
    return 0


def _skills_command(args: argparse.Namespace) -> int:
    client = _client(args)
    if args.skills_command == "list":
        _print_json(client.request("GET", "/api/extensions"))
    elif args.skills_command == "toggle":
        _print_json(client.request("POST", f"/api/skills/{urllib.parse.quote(args.name)}/toggle", {"enabled": args.enabled}))
    elif args.skills_command == "grants":
        _print_json(client.request("POST", f"/api/skills/{urllib.parse.quote(args.name)}/grants", {"items": args.items}))
    elif args.skills_command == "queue":
        _print_json(client.request("GET", "/api/skills/lifecycle-queue"))
    return 0


def _marketplace_command(args: argparse.Namespace) -> int:
    client, hub = _client(args), args.hub
    query, slug, name = (getattr(args, key, "") or "" for key in ("query", "slug", "name"))
    if hub == "clawhub":
        paths = {
            "search": f"/api/marketplace/clawhub/search?q={urllib.parse.quote(query)}",
            "installed": "/api/marketplace/clawhub/installed",
            "preview": f"/api/marketplace/clawhub/preview/{urllib.parse.quote(slug)}",
            "install": "/api/marketplace/clawhub/install",
            "update": f"/api/marketplace/clawhub/update/{urllib.parse.quote(name)}",
            "uninstall": f"/api/marketplace/clawhub/uninstall/{urllib.parse.quote(name)}",
        }
    else:  # ouroboroshub is the compatibility spelling of sources
        if args.marketplace_command in {"install", "preview"} and "/" not in slug:
            offered = client.request("GET", f"/api/skill-catalog/search?q={urllib.parse.quote(slug)}")
            item = next((item for item in offered.get("items", []) if item.get("name") == slug and
                         item.get("source_id") in {"ouroboros", "ouroboros-community"}), None)
            if item is None:
                raise CLIError(f"The public hub does not offer {slug!r}; use a catalog id <source>/<name>.")
            slug = item["id"]
        item = urllib.parse.quote(slug, safe="/")
        paths = {
            "search": f"/api/skill-catalog/search?q={urllib.parse.quote(query)}",
            "installed": "/api/marketplace/ouroboroshub/installed" if hub == "ouroboroshub" else "/api/extensions",
            "preview": f"/api/skill-catalog/item/{item}",
            "install": "/api/skill-catalog/install",
            "update": f"/api/skills/{urllib.parse.quote(name)}/update",
            "uninstall": f"/api/skills/{urllib.parse.quote(name)}/uninstall",
        }
    method = "GET" if args.marketplace_command in {"search", "installed", "preview"} else "POST"
    body: dict = {}
    if args.marketplace_command == "install":
        body = {"slug": slug} if hub == "clawhub" else {"id": slug}
    elif args.marketplace_command == "update":
        body = {**({} if hub == "clawhub" else {"mode": "replace"}), **({"author": args.author} if args.author else {})}
    _print_json(client.request(method, paths[args.marketplace_command], body if method == "POST" else None))
    return 0


def _local_model_command(args: argparse.Namespace) -> int:
    method = "GET" if args.local_model_command == "status" else "POST"
    body: Dict[str, Any] = {}
    if args.local_model_command == "start":
        body = {
            "source": args.source,
            "filename": args.filename,
            "port": args.port,
            "n_gpu_layers": args.n_gpu_layers,
            "n_ctx": args.n_ctx,
            "chat_format": args.chat_format,
        }
    _print_json(_client(args).request(method, f"/api/local-model/{args.local_model_command}", body if method == "POST" else None))
    return 0


def _mcp_command(args: argparse.Namespace) -> int:
    method = "GET" if args.mcp_command == "status" else "POST"
    body = {"server_id": args.server_id} if getattr(args, "server_id", "") else {}
    _print_json(_client(args).request(method, f"/api/mcp/{args.mcp_command}", body if method == "POST" else None))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ouroboros")
    parser.add_argument("--url", default="", help="Ouroboros server URL")
    subparsers = parser.add_subparsers(dest="command")

    server_parser = subparsers.add_parser("server", help="run the Ouroboros web server")
    server_parser.add_argument("--host", default="", help="host/interface to bind")
    server_parser.add_argument("--port", type=int, default=0, help="port to bind")
    server_parser.add_argument("--no-ui", action="store_true", help="accepted for CLI parity; server mode has no desktop UI")
    server_parser.set_defaults(func=_server_command)

    status = subparsers.add_parser("status", help="show runtime status")
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=_status_command)

    interactive = subparsers.add_parser("interactive", allow_abbrev=False,
                                        help="talk with Ouroboros in this terminal (also bare on a terminal)")
    interactive.add_argument("--start", action="store_true",
                             help="start the local Ouroboros when none answers (the app opens its window)")
    interactive.set_defaults(func=_interactive_command)

    run = subparsers.add_parser("run", help="run a managed headless task")
    run.add_argument("--start", action="store_true", help="start a local server if attach fails")
    run.add_argument("--workspace", default="", help="external workspace root")
    run.add_argument("--project-id", default="", help="per-project facts scope id (else derived from the workspace path)")
    run.add_argument("--title", default="", help="owner-facing task name (else derived from the prompt's first line)")
    run.add_argument("--memory-mode", choices=["shared", "forked", "empty"], default="")
    run.add_argument("--attach", action="append", default=[])
    run.add_argument("--jsonl", action="store_true")
    run.add_argument("--quiet", action="store_true")
    run.add_argument("--no-stream", action="store_true")
    run.add_argument("--detach", action="store_true", help="create the task and print its task id without waiting")
    run.add_argument("--timeout", type=float, default=0.0,
                     help="calendar seconds from submission, queue included; also bounds this wait (0 = no limit)")
    run.add_argument("--execution-timeout", type=float, default=0.0,
                     help="execution seconds excluding queue and confirmed quota/Pause/sleep; tools count (0 = no limit)")
    run.add_argument("--patch", action="store_true", help="print workspace patch instead of final answer")
    run.add_argument("--patch-out", default="", help="write workspace patch to this path")
    run.add_argument("--result-json-out", default="", help="write final task result JSON to this path")
    run.add_argument("--disable-tools", action="append", default=[], help="comma-separated tool names to withhold from this task")
    run.add_argument(
        "--task-metadata-json", default="",
        help="JSON object merged into the task metadata (e.g. budget_profile); "
        "host-owned keys delegation_role/source cannot be overridden")
    run.add_argument("--actor-id", default="cli")
    run.add_argument(
        "--reasoning-effort", default=None,
        help="explicit reasoning effort this root task starts on (a tier of the effort scale); "
        "omitted = the configured Task default")
    run.add_argument("--delegation-role", default="root")
    run.add_argument(
        "--prompt-file", default="",
        help="read the task prompt from this UTF-8 file ('-' = stdin); mutually "
        "exclusive with the positional prompt (E2BIG hygiene for bulk prompts)")
    run.add_argument("prompt", nargs=argparse.REMAINDER)
    run.set_defaults(func=_run_command)

    tasks = subparsers.add_parser("tasks", help="inspect managed tasks")
    task_sub = tasks.add_subparsers(dest="tasks_command", required=True)
    task_list = task_sub.add_parser("list")
    task_list.add_argument("--limit", type=int, default=50)
    task_list.add_argument("--status", default="")
    task_list.set_defaults(func=_tasks_list_command)
    task_show = task_sub.add_parser("show")
    task_show.add_argument("task_id")
    task_show.set_defaults(func=_tasks_show_command)
    task_watch = task_sub.add_parser("watch")
    task_watch.add_argument("task_id")
    task_watch.add_argument("--jsonl", action="store_true")
    task_watch.set_defaults(func=_tasks_watch_command)
    task_cancel = task_sub.add_parser("cancel")
    task_cancel.add_argument("task_id")
    task_cancel.set_defaults(func=_tasks_cancel_command)

    chat = subparsers.add_parser("chat", help="send chat messages and read history")
    chat_sub = chat.add_subparsers(dest="chat_command", required=True)
    chat_send = chat_sub.add_parser("send", allow_abbrev=False)
    chat_send.add_argument(
        "--from-agent", action="append", metavar="LABEL",
        help="leave the text as a note from this agent (not your own words); flags go before the text, then --")
    for flag, field in list(NOTE_FLAGS.items())[1:]:  # with --from-agent only: a room, a key, a return address
        chat_send.add_argument(flag, dest=field.replace(".", "_"), action="append", metavar=field.split(".")[-1].upper())
    chat_send.add_argument("text", nargs=argparse.REMAINDER)
    chat_send.set_defaults(func=_chat_send_command)
    chat_history = chat_sub.add_parser("history")
    chat_history.add_argument(
        "--limit", type=int, default=None,
        help="conversation rows to fetch (server-capped; omitted, zero or negative = the server's default window)",
    )
    chat_history.set_defaults(func=_chat_history_command)

    recall = subparsers.add_parser(
        "recall", help="find dialogue rows by words or reopen one row (no model turn)",
        description="Find dialogue rows by words, or reopen one row, without a model turn. A search across rooms "
                    "uses the word index when available. Broad searches can take several seconds. A very common word "
                    "or an unusable index, including one still building, can require a full scan lasting a minute or "
                    "more. Give --room-id to search one room.")
    form = recall.add_mutually_exclusive_group(required=True)
    form.add_argument("--words", action="append", help="word prefixes that must all occur in one field of one row "
                      "(quote a part for an exact word or phrase); repeat for alternatives")
    form.add_argument("--row", help="reopen one row by the address a search printed")
    recall.add_argument("--room-id", dest="room_id", help="one room's chat id (1 is Main); default every room")
    recall.add_argument("--voice", choices=["owner"], help="only the owner's rows (a card they answered included)")
    recall.add_argument("--order", choices=["newest", "oldest"], help="direction of time (default newest)")
    recall.add_argument("--date-from", dest="date_from", help="ISO-8601 lower bound")
    recall.add_argument("--date-to", dest="date_to", help="ISO-8601 upper bound")
    recall.add_argument("--count", type=int, help="rows per page (server default 20, at most 100)")
    recall.add_argument("--offset", type=int, help="continue a page")
    recall.add_argument("--snapshot", help="the snapshot a page printed, to continue the same capture")
    recall.set_defaults(func=_recall_command)

    logs = subparsers.add_parser("logs", help="read runtime logs")
    logs_sub = logs.add_subparsers(dest="logs_command", required=True)
    logs_tail = logs_sub.add_parser("tail")
    logs_tail.add_argument("name", choices=["chat", "progress", "events", "tools", "supervisor"])
    logs_tail.add_argument("--limit", type=int, default=100)
    logs_tail.add_argument("--task-id", default="")
    logs_tail.add_argument("--json", action="store_true")
    logs_tail.set_defaults(func=_logs_tail_command)
    logs_follow = logs_sub.add_parser("follow")
    logs_follow.add_argument("name", choices=["chat", "progress", "events", "tools", "supervisor"])
    logs_follow.add_argument("--limit", type=int, default=100)
    logs_follow.add_argument("--interval", type=float, default=2.0)
    logs_follow.set_defaults(func=_logs_follow_command)

    evolve = subparsers.add_parser("evolve", help="control evolution mode")
    evolve.set_defaults(func=_evolve_command)
    evo_sub = evolve.add_subparsers(dest="evolve_command", required=True)
    evo_sub.add_parser("start").add_argument("objective", nargs="*", help="Optional evolution campaign objective")
    evo_sub.add_parser("stop")
    evo_sub.add_parser("status")
    evo_sub.add_parser("watch").add_argument("--interval", type=float, default=5.0)

    schedule = subparsers.add_parser("schedule", help="manage scheduled tasks")
    schedule.set_defaults(func=_schedule_command)
    schedule_sub = schedule.add_subparsers(dest="schedule_command", required=True)
    schedule_sub.add_parser("list")
    schedule_add = schedule_sub.add_parser("add")
    schedule_add.add_argument("--name", required=True)
    schedule_add.add_argument("--cron", required=True, help="5-field cron expression")
    schedule_add.add_argument("--timezone", default="", help="Optional IANA timezone")
    schedule_add.add_argument("--until", default="", help="When the series ends: ISO 8601 with a UTC offset (blank = no end)")
    schedule_add.add_argument("--reasoning-effort", default=None,
                              help="explicit starting effort of each fired task; omitted = the Task default")
    schedule_add.add_argument("prompt", nargs="*", help="Task prompt to enqueue")
    schedule_sub.add_parser("remove").add_argument("schedule_id")

    _add_settings_parser(subparsers)
    _add_skills_parser(subparsers)
    _add_marketplace_parser(subparsers)
    _add_local_model_parser(subparsers)
    _add_mcp_parser(subparsers)
    from ouroboros.cli_peer import add_link_parser

    add_link_parser(subparsers)
    return parser


def _add_settings_parser(subparsers: argparse._SubParsersAction) -> None:
    settings = subparsers.add_parser("settings", help="read/update settings through gateway")
    sub = settings.add_subparsers(dest="settings_command", required=True)
    get = sub.add_parser("get")
    get.add_argument("key", nargs="?")
    get.set_defaults(func=_settings_get_command)
    setp = sub.add_parser("set")
    setp.add_argument("key")
    setp.add_argument("value")
    setp.add_argument("--confirm", default="", help="for GITHUB_REPO or a skill as OUROBOROS_WEBSEARCH_BACKEND: the "
                                                    "confirmation this command showed")
    setp.set_defaults(func=_settings_set_command)
    mode = sub.add_parser("runtime-mode")
    mode.add_argument("mode", choices=["light", "advanced", "pro", "cyber_pro"])
    mode.set_defaults(func=_owner_runtime_mode_command)
    context_mode = sub.add_parser("context-mode")
    context_mode.add_argument("mode", choices=["nano", "low", "max"])
    context_mode.set_defaults(func=_owner_context_mode_command)
    grant = sub.add_parser("auto-grant")
    grant.add_argument("enabled", choices=["on", "off"])
    grant.set_defaults(func=_owner_auto_grant_command)


def _add_skills_parser(subparsers: argparse._SubParsersAction) -> None:
    skills = subparsers.add_parser("skills", help="skills lifecycle wrappers")
    skills.set_defaults(func=_skills_command)
    sub = skills.add_subparsers(dest="skills_command", required=True)
    sub.add_parser("list")
    sub.add_parser("queue")
    toggle = sub.add_parser("toggle")
    toggle.add_argument("name")
    toggle.add_argument("--enabled", action=argparse.BooleanOptionalAction, default=True)
    grants = sub.add_parser("grants")
    grants.add_argument("name")
    grants.add_argument("items", nargs="+")


def _add_marketplace_parser(subparsers: argparse._SubParsersAction) -> None:
    market = subparsers.add_parser("marketplace", help="marketplace wrappers")
    market.add_argument("hub", choices=["clawhub", "sources", "ouroboroshub"], help="ouroboroshub is an alias of sources")
    market.set_defaults(func=_marketplace_command)
    sub = market.add_subparsers(dest="marketplace_command", required=True)
    sub.add_parser("search").add_argument("query", nargs="?")
    sub.add_parser("installed")
    for verb in ("preview", "install"):
        sub.add_parser(verb).add_argument("slug")
    for verb in ("update", "uninstall"):
        sub.add_parser(verb).add_argument("name")
    sub.choices["update"].add_argument("--author", default="", help="ClawHub: whose skill a copy without a recorded author follows")


def _add_local_model_parser(subparsers: argparse._SubParsersAction) -> None:
    local = subparsers.add_parser("local-model", help="local model lifecycle wrappers")
    local.set_defaults(func=_local_model_command)
    sub = local.add_subparsers(dest="local_model_command", required=True)
    sub.add_parser("status")
    start = sub.add_parser("start")
    start.add_argument("source")
    start.add_argument("--filename", default="")
    start.add_argument("--port", type=int, default=8766)
    start.add_argument("--n-gpu-layers", type=int, default=-1)
    start.add_argument("--n-ctx", type=int, default=0)
    start.add_argument("--chat-format", default="")
    for name in ("stop", "test", "install-runtime"):
        sub.add_parser(name)


def _add_mcp_parser(subparsers: argparse._SubParsersAction) -> None:
    mcp = subparsers.add_parser("mcp", help="MCP wrappers")
    mcp.set_defaults(func=_mcp_command)
    sub = mcp.add_subparsers(dest="mcp_command", required=True)
    sub.add_parser("status")
    for verb in ("refresh", "test"):
        sub.add_parser(verb).add_argument("--server-id", default="")


def _client(args: argparse.Namespace, *, start: bool = False) -> OuroborosHTTPClient:
    client = OuroborosHTTPClient(getattr(args, "url", "") or "")
    own = None
    if start and not (getattr(args, "url", "") or os.environ.get("OUROBOROS_URL", "").strip()):
        from ouroboros.launch_roots import data_dir
        from ouroboros.server_process import serves_data_root

        own = data_dir()
    answered = False
    try:
        client.request("GET", "/api/health")
        own_server = own is not None and serves_data_root(client.base_url, own)
        if not start or own is None or own_server:
            return client
        answered = True
    except ConnectionCLIError:
        if not start:
            raise
    parsed = urllib.parse.urlparse(client.base_url)
    host = (parsed.hostname or DEFAULT_HOST).lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise CLIError("--start can only launch a local loopback Ouroboros server")
    proc = _start_local_server(client.base_url)
    if answered:
        print(f"the Ouroboros answering at {client.base_url} is not the one for {own}; starting its own "
              "server (pass --url to use the one answering)", file=sys.stderr, flush=True)
    client = _wait_for_started_tasks(client, proc, data_dir=own)
    client.started_here = True
    return client


def _wait_for_started_tasks(client: OuroborosHTTPClient, proc, *, data_dir=None) -> OuroborosHTTPClient:
    """Wait for this source server's task recovery (older health: dialogue or ready), failure or exit.
    Follow only the launched root even when it takes a fallback port."""
    from ouroboros.host_notice import SAVED_QUEUE_WORDS, step_catalog
    if data_dir is not None:
        from ouroboros.server_process import serves_data_root
    last_line = ""
    while proc.poll() is None:
        if data_dir is not None:
            url = _default_base_url().rstrip("/")
            client = client if url == client.base_url else OuroborosHTTPClient(url)
            if not serves_data_root(url, data_dir):
                time.sleep(0.5)
                continue
        try:
            health = client.request("GET", "/api/health")
        except CLIError:
            time.sleep(0.5)
            continue
        boot = health.get("boot") if isinstance(health, dict) else None
        if not isinstance(boot, dict):
            return client
        phase = str(boot.get("phase") or "")
        if phase == "failed":
            error = boot.get("error") or "unknown"
            raise CLIError(f"server start failed at {client.base_url}: {error}")
        tasks_ready = boot.get("tasks_ready")
        chat_closed = boot.get("dialogue_ready") is False  # health does not report provider configuration
        if tasks_ready is False and phase == "ready":
            raise CLIError(f"server boot finished at {client.base_url}, but pooled tasks are unavailable"
                           f"{'; configure a model provider if none is set up' if chat_closed else ''}; see /api/health")
        if tasks_ready is True or (tasks_ready is None and boot.get("dialogue_ready") is True):
            if not chat_closed:
                return client
        elif phase != "ready":  # still booting: name the step it waits on and keep waiting
            held = next((row["wait"] for row in boot.get("steps") or ()
                         if isinstance(row, dict) and isinstance(row.get("wait"), dict)), {})
            cause = SAVED_QUEUE_WORDS.get(str(held.get("code", "")), ("(waiting for a startup step)" if held else "",))[0]
            action = step_catalog().get(str(held.get("step", "")), "") if held else ""
            shown = " ".join(filter(None, (phase, cause, action)))
            if shown != last_line:
                print(f"server boot: {shown}", file=sys.stderr, flush=True)
                last_line = shown
            time.sleep(0.5)
            continue
        # Ready, but the chat never opened (providerless, or its opening failed): keep the guidance visible
        print("server ready, but its chat is not accepting messages yet: configure a model provider, "
              "or see the failed boot step in /api/health", file=sys.stderr, flush=True)
        return client
    raise CLIError(f"server exited with code {proc.returncode} before it became ready at {client.base_url}")


def _default_base_url(*, installation: bool = False) -> str:
    env_url = "" if installation else os.environ.get("OUROBOROS_URL", "").strip()
    if env_url:
        return env_url
    port = DEFAULT_PORT
    try:
        from ouroboros.config import resolve_port_file

        explicit = any(os.environ.get(k, "").strip() for k in ("OUROBOROS_PORT_FILE", "OUROBOROS_DATA_DIR", "OUROBOROS_APP_ROOT"))
        client_port = "" if explicit or installation else os.environ.get("OUROBOROS_CLIENT_PORT_FILE", "").strip()
        port_path = pathlib.Path(client_port) if client_port else resolve_port_file()
        port_text = port_path.read_text(encoding="utf-8").strip()
        if port_text:
            port = int(port_text)
    except Exception:
        pass
    return f"http://{DEFAULT_HOST}:{port}"


def _start_local_server(base_url: str) -> subprocess.Popen:
    if os.environ.get("OUROBOROS_PACKAGED_CLI") == "1":
        raise CLIError("packaged CLI must launch the desktop app for --start, not source server.py")
    from ouroboros.launch_roots import TUPLE_KEYS, WORK_ROOT_KEYS, StartRefused, bind_caller_path, direct_entry_environment, own_folder, packaged_body
    from ouroboros.platform_layer import subprocess_new_group_kwargs

    source = own_folder()
    try:  # the server's own refusal would be lost with its discarded output
        direct_entry_environment(source)
    except StartRefused as exc:
        raise CLIError(f"server not started: {exc}") from None
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or DEFAULT_HOST
    port = int(parsed.port or DEFAULT_PORT)
    # The caller's project is not an import root for this installation. Resolve its explicit path overrides
    # before changing cwd; unselected roots still derive in the server's ordinary launch entry.
    packaged = packaged_body()
    env = {**os.environ, **({} if packaged else {"PYTHONPATH": str(source)})}
    env.pop("OUROBOROS_SERVER_REEXEC_ARGV_JSON", None)  # a calling server's own command line, never this one's restart
    for key in TUPLE_KEYS:
        if key in env and (key != "OUROBOROS_PORT_FILE" or env[key].strip()):
            value = env[key].strip() if key == "OUROBOROS_PORT_FILE" else env[key]
            env[key] = str(bind_caller_path(pathlib.Path(value)))
    for key in WORK_ROOT_KEYS:
        if (value := env.get(key, "").strip()) and not value.startswith("~"):
            env[key] = str(bind_caller_path(pathlib.Path(value)))
    # An installed package's folder is a library, not a place to run in; its script finds its own siblings from any other.
    entry = [str(source / "server.py")] if packaged else ["-m", "ouroboros.cli", "server"]
    cmd = [sys.executable, *entry, "--host", host, "--port", str(port)]
    return subprocess.Popen(
        cmd,
        cwd=pathlib.Path.home() if packaged else source,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **subprocess_new_group_kwargs(),
    )


def _deadline_wait_timeout(timeout_sec: float) -> float:
    if not timeout_sec or timeout_sec <= 0:
        return 0.0
    from ouroboros.config import get_finalization_grace_sec

    grace = float(get_finalization_grace_sec())
    return float(timeout_sec) + max(0.0, min(grace, 300.0)) + 5.0


def _watch_task(
    client: OuroborosHTTPClient,
    task_id: str,
    *,
    jsonl: bool,
    quiet: bool,
    timeout_sec: float,
) -> None:
    """Follow a task's event stream until its terminal result.

    Streams with POST v2 (resumable cursor); falls back to GET with a sequence
    number only when the first connection, before any event, fails with HTTP 405.
    Replays are deduplicated by log identity over the most recent 4096 identities.
    A stream that broke off after its cursor moved reconnects from the last event
    consumed; one that broke off without moving it is a connection error, so a
    failure that recurs at the same place is reported, never retried forever.
    """
    cursor: Optional[dict] = None
    legacy_seq = 0
    legacy = False
    first_connection = True
    # Bounded overlap suppression across explicit view replays. Older repeats
    # outside this recent window may reappear; no infinite exactly-once claim.
    seen: OrderedDict[str, None] = OrderedDict()
    final = False
    deadline = time.time() + timeout_sec if timeout_sec and timeout_sec > 0 else None
    while not final:
        remaining = deadline - time.time() if deadline is not None else float("inf")
        if remaining <= 0:
            raise TaskTimeoutCLIError(f"task {task_id} did not finish within {timeout_sec:g}s")
        # A zero server wait selects a snapshot, bypassing progress catch-up.
        # Follow for the last fraction as well; frame acceptance still checks the deadline.
        wait_param = max(1, int(min(30, remaining)))
        request_timeout = min(40.0, remaining + 1.0)
        path = f"/api/tasks/{urllib.parse.quote(task_id)}/events"
        saw_event = False
        resumed_from = (cursor, legacy_seq)
        try:
            events = (client.stream_sse(f"{path}?cursor={legacy_seq}&wait={wait_param}", timeout=request_timeout)
                      if legacy else client.stream_sse(path, timeout=request_timeout,
                          body={"v": 2, "wait": wait_param, "cursor": cursor}))
            for event in events:
                if deadline is not None and time.time() >= deadline:
                    raise TaskTimeoutCLIError(f"task {task_id} did not finish within {timeout_sec:g}s")
                saw_event = True
                if event.get("type") == "error":
                    raise CLIError(str(event.get("error") or "task stream failed"))
                identity = str(event.get("event_id") or "")
                duplicate = bool(identity) and identity in seen
                if not duplicate:
                    if jsonl:
                        print(json_dumps_utf8(event, ensure_ascii=False), flush=True)
                    elif not quiet:
                        rendered = _render_event_for_stderr(event)
                        if rendered:
                            print(rendered, file=sys.stderr, flush=True)
                if event.get("type") == "task_result":
                    final = _is_terminal_result((event.get("data") or {}))
                if identity:
                    seen[identity] = None
                    seen.move_to_end(identity)
                    if len(seen) > 4096:
                        seen.popitem(last=False)
                # Advance only after the complete envelope was consumed. A
                # result snapshot has no log identity and is never deduplicated.
                if not legacy:
                    next_cursor = event.get("cursor")
                    if not isinstance(next_cursor, dict):
                        raise CLIError("v2 task event is missing its cursor")
                    cursor = next_cursor
                legacy_seq = max(legacy_seq, int(event.get("seq") or legacy_seq))
        except StreamInterruptedCLIError:
            if deadline is not None and time.time() >= deadline:
                raise TaskTimeoutCLIError(f"task {task_id} did not finish within {timeout_sec:g}s")
            if (cursor, legacy_seq) == resumed_from:
                raise  # nothing this connection delivered moved the stream
        except CLIError as exc:
            if (first_connection and not saw_event and not legacy
                    and isinstance(exc.__cause__, urllib.error.HTTPError) and exc.__cause__.code == 405):
                legacy, first_connection = True, False
                continue
            raise
        first_connection = False
        if not saw_event:
            time.sleep(0.5)


def _wait_task(client: OuroborosHTTPClient, task_id: str, *, timeout_sec: float) -> Dict[str, Any]:
    deadline = time.time() + timeout_sec if timeout_sec and timeout_sec > 0 else float("inf")
    while (remaining := deadline - time.time()) > 0:
        try:
            result = client.request("GET", f"/api/tasks/{urllib.parse.quote(task_id)}", timeout=min(client.timeout, remaining))
        except ConnectionCLIError:
            if time.time() < deadline:
                raise
            break
        if _is_terminal_result(result):
            return result
        time.sleep(max(0.0, min(1.0, deadline - time.time())))
    raise TaskTimeoutCLIError(f"task {task_id} did not finish within {timeout_sec:g}s")


def _parse_sse_lines(resp: Iterable[bytes]) -> Iterator[Dict[str, Any]]:
    data_lines: List[str] = []
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").rstrip("\n")
        if not line:
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines = []
                try:
                    yield json.loads(payload)
                except json.JSONDecodeError:
                    pass
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())


def _render_event_for_stderr(event: Dict[str, Any]) -> str:
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    etype = str(event.get("type") or "")
    if etype == "progress":
        return str(data.get("content") or data.get("text") or "").strip()
    if etype == "tool_call":
        return f"tool: {data.get('tool', '?')}"
    if etype in {"task_done", "task_metrics"}:
        return f"{etype}: {data.get('task_id', '')}"
    if etype in {"cursor_replay", "history_gap"}:
        return f"{etype}: {event.get('reason', '')}"
    return ""


def _patch_bytes_from_result(
    client: OuroborosHTTPClient,
    task_id: str,
    result: Dict[str, Any],
    *,
    strict: bool,
) -> bytes:
    bundle = result.get("artifact_bundle") if isinstance(result.get("artifact_bundle"), dict) else {}
    artifact_status = str(bundle.get("status") or result.get("artifact_status") or "").lower()
    def artifact_url(row):
        name = row.get("name") or pathlib.Path(str(row.get("path") or "")).name
        if not name:
            name = "workspace_patch.json" if row.get("kind") == "workspace_patch_manifest" else "workspace.patch"
        selector = "?" + urllib.parse.urlencode({"relpath": row["relpath"]}) if row.get("relpath") else ""
        capture_id = result["task_id"] if result.get("retry_lineage") else task_id
        return f"/api/tasks/{urllib.parse.quote(capture_id)}/artifacts/{urllib.parse.quote(name)}{selector}"

    if "workspace_capture" in result:
        from ouroboros.workspace_capture_result import checked_bytes, checked_capture, fault_text, legacy_patch_bytes

        raw, manifest = b"", {}

        def verify(row, is_patch):
            nonlocal raw
            if is_patch:
                raw = checked_bytes(client.get_bytes(artifact_url(row)), row)
            else:
                client.get_bytes(artifact_url(row), verify_only=row)

        try:
            if "legacy_patch_size" in result["workspace_capture"]:
                raw = legacy_patch_bytes(result, lambda row: client.get_bytes(artifact_url(row)), manifest)
                if strict and not raw:
                    raise PatchCLIError("workspace patch artifact is empty")
                return raw
            checked_capture(result, lambda row: client.get_bytes(artifact_url(row)), verify, manifest)
        except (CLIError, ValueError, KeyError, TypeError, OSError) as exc:
            raise PatchCLIError(f"workspace capture unavailable: {exc}") from exc
        finally:
            for row in manifest.get("other_artifact_faults", ()):
                print(f"warning: artifact bundle {artifact_status}: {fault_text(row)}", file=sys.stderr)
        if raw:
            return raw
        if strict:
            if manifest["status"] == "ready_no_changes":
                raise PatchCLIError("workspace patch artifact has no changes")
            raise PatchCLIError("This result is delivered as complete files rather than a Git patch; inspect workspace_patch.json.")
        return b""
    if result.get("native_capture_pending") or any(
            row.get("kind") == "workspace_capture_history" for row in result.get("artifacts") or [] if isinstance(row, dict)):
        raise PatchCLIError("current workspace capture cannot be verified")
    if artifact_status == "failed":
        raise PatchCLIError(str(result.get("artifact_error") or "workspace patch artifact failed"))
    if artifact_status == "missing":
        raise PatchCLIError("workspace patch artifact is missing")
    if artifact_status == "ready_no_changes":
        if strict:
            raise PatchCLIError("workspace patch artifact has no changes")
        return b""
    if artifact_status in {"pending", "finalizing"}:
        raise PatchCLIError(f"workspace patch artifact is not finalized (artifact_status={artifact_status})")
    artifacts = [artifact for artifact in result.get("artifacts") or [] if isinstance(artifact, dict)]
    patch_artifact = next((artifact for artifact in artifacts if artifact.get("kind") == "workspace_patch"), None)
    if patch_artifact is None:
        patch_artifact = next((
            artifact
            for artifact in artifacts
            if artifact.get("kind") != "workspace_capture_history" and "/" not in str(artifact.get("relpath") or "")
            and str(artifact.get("name") or pathlib.Path(str(artifact.get("path") or "")).name) == "workspace.patch"
        ), None)
    if patch_artifact is not None:
        patch_status = str(patch_artifact.get("status") or "").lower()
        if patch_status == "missing":
            raise PatchCLIError("workspace patch artifact is missing")
        if patch_status == "failed":
            raise PatchCLIError("workspace patch artifact failed")
        raw = client.get_bytes(artifact_url(patch_artifact))
        if patch_artifact.get("sha256"):
            from ouroboros.workspace_capture_result import checked_bytes
            try:
                checked_bytes(raw, patch_artifact)
            except ValueError as exc:
                raise PatchCLIError(str(exc)) from exc
        if strict and not raw:
            raise PatchCLIError("workspace patch artifact is empty")
        return raw
    if strict:
        manifest_artifact = next((item for item in artifacts if item.get("kind") == "workspace_patch_manifest"), None)
        if manifest_artifact is not None:
            manifest = json.loads(client.get_bytes(artifact_url(manifest_artifact)))
            if manifest.get("capture_kind") in {"directory_direct", "engine_directory"} or manifest.get("file_outputs"):
                raise PatchCLIError(
                    "This result is delivered as complete files. Inspect workspace_patch.json and its file references.")
        raise PatchCLIError("workspace patch artifact is missing")
    return b""


def _await_cost_finality(
    client: "OuroborosHTTPClient",
    task_id: str,
    result: Dict[str, Any],
    *,
    grace_sec: float = 60.0,
) -> Dict[str, Any]:
    """Bounded wait for the post-task cost checkpoint (v6.74.0, C5).

    ``task_cost_finalized`` is emitted ONLY for ``completed``/``degraded``
    outcomes (post_task_checkpoint), so any other terminal status reads
    immediately — an unconditional wait would hang forever on a failed or
    cancelled task. Within the grace window the reader polls until the result
    reports ``cost_final`` (or ``cost_with_children_partial`` false); past it,
    the partial-marked result is returned as-is — the partial flags stay
    visible, disclosed rather than blocking."""
    status = str(result.get("status") or "").lower()
    if status not in {"completed", "degraded"}:
        return result
    # Wait ONLY when the result EXPLICITLY says cost is still partial. A record
    # without the checkpoint fields (older results, minimal test fixtures) has
    # nothing to wait for and reads immediately.
    if result.get("cost_final") is not False and result.get("cost_with_children_partial") is not True:
        return result
    deadline = time.time() + max(0.0, float(grace_sec))
    latest = result
    while time.time() < deadline:
        time.sleep(min(2.0, max(0.1, deadline - time.time())))
        try:
            latest = client.request(
                "GET", f"/api/tasks/{urllib.parse.quote(task_id)}",
            )
        except CLIError:
            return result
        if (latest.get("cost_final") is not False and latest.get("cost_with_children_partial") is not True
                and (latest.get("cost_final") or latest.get("cost_with_children_partial") is False)):
            return latest
    return latest


def _is_terminal_result(result: Dict[str, Any]) -> bool:
    status = str(result.get("status") or "").lower()
    from ouroboros.task_status import SETTLED_STATUSES
    if status not in SETTLED_STATUSES:
        return False
    bundle = result.get("artifact_bundle") if isinstance(result.get("artifact_bundle"), dict) else {}
    artifact_status = str(bundle.get("status") or result.get("artifact_status") or "").lower()
    return artifact_status not in {"pending", "finalizing"}


def _is_terminal_success(result: Dict[str, Any]) -> bool:
    if str(result.get("status") or "").lower() != "completed":
        return False
    artifact_status = str(result.get("artifact_status") or "").lower()
    bundle = result.get("artifact_bundle") if isinstance(result.get("artifact_bundle"), dict) else {}
    bundle_status = str(bundle.get("status") or "").lower()
    bad_artifact_states = {"failed", "pending", "finalizing", "missing"}
    if artifact_status in bad_artifact_states or bundle_status in bad_artifact_states:
        return False
    try:
        from ouroboros.outcomes import normalize_outcome_axes
        axes = normalize_outcome_axes(result)
    except Exception:
        axes = result.get("outcome_axes") if isinstance(result.get("outcome_axes"), dict) else {}
    execution = axes.get("execution") if isinstance(axes.get("execution"), dict) else {}
    objective = axes.get("objective") if isinstance(axes.get("objective"), dict) else {}
    if str(execution.get("status") or "ok").lower() != "ok":
        return False
    if str(objective.get("status") or "not_evaluated").lower() in {"fail", "degraded"}:
        return False
    return True


def _print_json(data: Any) -> None:
    print(json_dumps_utf8(data, ensure_ascii=False, indent=2))


def _terminal_available() -> bool:
    return bool(sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty())


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    console, argv = argv is None, sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    command = getattr(args, "func", _interactive_command if not argv and _terminal_available() else None)
    if command is None:
        parser.print_help()
        return 0
    try:
        return int(command(args))
    except (CLIError, KeyboardInterrupt) as exc:
        print("" if (stopped := isinstance(exc, KeyboardInterrupt)) else f"error: {exc}", file=sys.stderr)
        answer = getattr(exc, "payload", None) or {}  # a start the server could not confirm names its task
        if left := getattr(exc, "task_id", "") or (answer.get("status") == "unconfirmed" and answer.get("task_id")):
            print(f"The task may be running. Look before you send it again: ouroboros tasks show {left}\n"
                  f"To stop it: ouroboros tasks cancel {left}", file=sys.stderr)
        if stopped and console:  # dies of the signal, all said above: a shell ends a loop of commands only then, not at 130
            sys.excepthook = lambda *_: None
            raise
        return 130 if stopped else 1 if isinstance(exc, (PatchCLIError, TaskTimeoutCLIError)) else 2


if __name__ == "__main__":
    from ouroboros.cli import main as canonical_main  # its classes are the ones its helpers raise; this file's are a copy

    sys.exit(canonical_main())
