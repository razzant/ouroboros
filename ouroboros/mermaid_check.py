"""The chat's own Mermaid, run on the server: which closed ``mermaid`` fences of an authored text it rejects (#4927).

One short Node process per request (``mermaid_env/check.mjs``) under the pin's Node, a tracked child with a deadline,
reads the text as the chat does (the vendored Marked and ``web/modules/chat_markdown_source.js`` of the builtin web
tree ``/static`` serves, ``server_web.resolve_web_dir``) and parses each closed ``mermaid`` fence with the vendored
``web/mermaid.min.js`` in a jsdom window. jsdom and its dependencies travel in Git as one archive
(``mermaid_env/jsdom-env.tar.gz``, made by ``scripts/build_mermaid_env.py``), so a clean checkout, a wheel, Docker,
the app and an ordinary Update carry them without npm. Each request unpacks the archive into its own temporary folder
and removes it when the request ends: a second or two for a text that names ``mermaid`` buys a tree no other request,
version or process shares, and nothing to keep or retire. One emission's checks share one unpacking and one deadline
(``Session``: its first check and its correction's, ``mermaid_repair``). A text with no line that could open a
``mermaid`` fence starts nothing.

Every failure of the environment (no prepared Node, a damaged archive, a stopping generation, a dead or silent
process) is ``None``: unknown, never a verdict on a diagram. Its cause is logged once per process.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import io
import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from typing import Any, Iterator, Optional

log = logging.getLogger(__name__)

ENV_DIR = pathlib.Path(__file__).resolve().with_name("mermaid_env")
RUNNER = ENV_DIR / "check.mjs"
_TIMEOUT_SEC = 60.0  # unpacking, then loading jsdom and Mermaid, take seconds; a busy computer gets room
# The child's whole environment: what a Node process needs to start on each platform, no keys, no NODE_OPTIONS.
_KEPT_ENV = ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL")
_logged: set[str] = set()
# A fence opening naming ``mermaid`` after any quote marks, list markers and indentation, and after any same-line
# whitespace marked trims from the info string (JavaScript's ``trim``: a nonbreaking space too): wider than ``isDiagram``.
_FENCE_OPENING = re.compile(r"^[ \t]*(?:(?:>|[-+*]|\d{1,9}[.)])[ \t]*)*(?:`{3,}|~{3,})(?:[^\S\n]|\ufeff)*mermaid",
                            re.MULTILINE)


class MermaidUnavailable(RuntimeError):
    """The check could not run; its diagrams are unknown."""


def names_mermaid(text: Any) -> bool:
    """The free test before any check: some line could open a fence whose language is literally ``mermaid``
    (``isDiagram``) inside any quote or list, so prose that only mentions Mermaid unpacks and starts nothing."""
    return isinstance(text, str) and "mermaid" in text and bool(_FENCE_OPENING.search(text.replace("\r", "\n")))


def _safe(name: str) -> bool:
    parts = name.split("/")
    return bool(name) and not name.startswith("/") and "\\" not in name and all(p not in ("", ".", "..") for p in parts)


@contextlib.contextmanager
def environment(deadline: Optional[float] = None) -> Iterator[pathlib.Path]:
    """The shipped jsdom tree, unpacked for one request into a fresh temporary folder that is removed when the request
    ends. The archive's SHA-256 must equal ``env.json``'s, and only folders and regular files at safe paths are
    written, each before ``deadline`` (epoch seconds)."""
    manifest = json.loads((ENV_DIR / "env.json").read_bytes())
    body = (ENV_DIR / str(manifest.get("archive") or "")).read_bytes()
    digest = str(manifest.get("sha256") or "")
    if len(digest) != 64 or hashlib.sha256(body).hexdigest() != digest:
        raise MermaidUnavailable("the shipped jsdom archive does not match its env.json digest")
    with tempfile.TemporaryDirectory(prefix="ouroboros-mermaid-", ignore_cleanup_errors=True) as folder:
        target = pathlib.Path(folder)
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as bundle:
            for member in bundle:
                if deadline is not None and time.time() >= deadline:
                    raise MermaidUnavailable("the check's window ended while its jsdom tree was unpacked")
                if not (member.isreg() or member.isdir()) or not _safe(member.name):
                    raise MermaidUnavailable(f"the jsdom archive holds an unsafe member {member.name!r}")
                path = target.joinpath(*member.name.split("/"))
                if member.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, open(path, "wb") as sink:
                    shutil.copyfileobj(source, sink)
        yield target


class Session:
    """One emission's checks under one ``deadline`` (epoch seconds), for whatever runs inside ``with``: the tree is
    unpacked on first use only, kept for the emission's later check and removed when the session closes; each child
    gets what is left of the deadline (``current``)."""

    def __init__(self, deadline: float) -> None:
        self.deadline, self._stack, self._folder, self._token = deadline, contextlib.ExitStack(), None, None

    def folder(self) -> pathlib.Path:
        if self._folder is None:
            self._folder = self._stack.enter_context(environment(self.deadline))
        return self._folder

    def __enter__(self) -> "Session":
        self._token = _SESSION.set(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        _SESSION.reset(self._token)
        self._stack.close()


_SESSION: contextvars.ContextVar[Optional[Session]] = contextvars.ContextVar("mermaid_check_session", default=None)


def current() -> Optional[Session]:
    """The emission's open ``Session``, if any."""
    return _SESSION.get()


def _node() -> str:
    """The pin's Node as it already is: a send never starts its download (the boot step prepares it)."""
    from ouroboros.platform_layer import resolve_bundled_node
    node = resolve_bundled_node()
    if not node:
        raise MermaidUnavailable("the pinned Node is not prepared")
    return node


def web_dir() -> pathlib.Path:
    """The builtin web tree the server serves at ``/static``: the checkout's, else the installed ``web`` package."""
    from ouroboros.config import REPO_DIR
    from ouroboros.server_web import resolve_web_dir
    return resolve_web_dir(pathlib.Path(REPO_DIR))


def _unavailable(cause: str) -> None:
    if cause not in _logged:
        _logged.add(cause)
        log.warning("The Mermaid check is unavailable, so diagrams stay unchecked: %s", cause)


def run(request: dict, *, timeout_sec: float = _TIMEOUT_SEC) -> Optional[dict]:
    """The runner's answer to one request (``check.mjs`` documents both), or None when the check could not run (also
    when the open ``Session``'s deadline left it no time)."""
    from ouroboros.platform_layer import merge_hidden_kwargs, subprocess_new_group_kwargs
    from ouroboros.process_containment import seconds_left
    from ouroboros.tools.shell_process import (CommandAdmissionClosed, _kill_process_group, contained_popen,
                                               retire_tracked, tracked_start)
    session = _SESSION.get()
    try:
        node = _node()
        with environment() if session is None else contextlib.nullcontext(session.folder()) as env_dir:
            if session is not None:
                timeout_sec = min(timeout_sec, session.deadline - time.time())
                if timeout_sec <= 0:
                    raise MermaidUnavailable("the check's window ended before its child could start")
            argv = [node, str(RUNNER), str(env_dir), str(web_dir())]
            env = {key: os.environ[key] for key in _KEPT_ENV if os.environ.get(key)}
            with tracked_start() as publish:
                proc = publish(contained_popen(
                    subprocess.Popen, argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    env=env, **merge_hidden_kwargs(subprocess_new_group_kwargs())))
            stop_by = None
            try:  # the folder outlives the child: it is removed only after the child has ended
                out, err = proc.communicate(json.dumps(request).encode("utf-8"), timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                stop_by = time.monotonic() + 5
                _kill_process_group(proc, deadline=stop_by)
                try:
                    proc.communicate(timeout=seconds_left(stop_by))
                except Exception:
                    pass
                raise MermaidUnavailable(f"no answer within {timeout_sec:.0f}s")
            finally:
                retire_tracked(proc, deadline=stop_by)
        try:
            answer = json.loads(out.decode("utf-8"))
        except ValueError:
            answer = None
        if proc.returncode != 0 or not isinstance(answer, dict) or answer.get("error"):
            detail = (answer or {}).get("error") if isinstance(answer, dict) else err.decode("utf-8", "replace")[-300:]
            raise MermaidUnavailable(f"the check ended with code {proc.returncode}: {detail}")
        return answer
    except CommandAdmissionClosed:
        return None  # a stopping generation starts nothing; the text goes as written
    except Exception as exc:  # only this computer's own check ran here: whatever broke it, its diagrams are unknown
        _unavailable(f"{type(exc).__name__}: {exc}")
        return None


def check(text: str, **kwargs: Any) -> Optional[list[dict]]:
    """Each closed ``mermaid`` fence of ``text`` as the chat reads it, in its order: ``index``, ``source``,
    ``verdict`` ("ok", "error" with Mermaid's ``message``, "too_long" or "unknown") and ``placed`` (whether a repair
    can rewrite it in place). [] for a text without one, None when the check could not run or the chat's reading of
    the text (math parked) finds other diagrams than its lines do."""
    if not names_mermaid(text):
        return []
    answer = run({"op": "check", "text": text}, **kwargs)
    if answer is None or not isinstance(answer.get("diagrams"), list):
        return None
    if not answer.get("consistent"):
        _unavailable("the chat's reading and the text's lines name different diagrams")
        return None
    return answer["diagrams"]


def repair(text: str, replacements: dict[int, str], **kwargs: Any) -> Optional[dict]:
    """``text`` with the replacements that parse and splice cleanly written into their diagrams' lines (every other
    byte unchanged): ``text``, ``applied`` (indexes) and ``rejected`` (index -> reason); None when it could not run."""
    answer = run({"op": "repair", "text": text,
                  "replacements": {str(index): source for index, source in replacements.items()}}, **kwargs)
    if answer is None or not isinstance(answer.get("text"), str):
        return None
    return answer
