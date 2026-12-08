"""The Startup Failed window: what failed, where the logs are, and this start's own last output.

``launcher.main`` opens it when its server never became ready. By then the failure has latched the launcher's
shutdown and stopped that server, so the page offers no retry of its own: opening Ouroboros again is the retry, and
closing the window keeps the launcher's pre-main close. A headless launcher prints the same details to stderr, and
the Windows box shown when pywebview cannot start names the same launcher log (``log_hint``). Nothing here starts or
stops a server: it words the facts the launcher hands over, after a bounded wait for the copy of the server's output.

Only what this start's own pipe carried is shown. ``agent_stdout.log`` is shared by every start, capped and rotated,
so its end can be an earlier start's (and a fresh install has no such file before its first start); the copy
(``process_logging.copy_capped_output``) keeps the last bytes it read from this start's pipe instead
(``StartOutput.tail``), exact by construction and kept even when a full disk refused them. That tail is decoded whole
in the child's own stream encoding and masked whole by the diagnostic copy's mask, ``redaction.redact_call_projection``
(configured Settings values, private-key blocks, secret shapes; it cannot judge prose fit to publish), before any line
of it is cut, and is escaped where the page shows it; when reading or masking fails, or the Settings values the mask
hides cannot be read, no excerpt is shown, and the exit code and paths stay. "Copy details" copies that same text in
the page itself: the details field selected and the engine's copy command, as the interface's own copy does in the
desktop shell; a refusal leaves the field selected and says so.
"""

from __future__ import annotations

import html
import locale
import logging
import os
import pathlib
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

from ouroboros.platform_layer import open_path_external

log = logging.getLogger(__name__)

COPY_SETTLE_SEC = 2.0  # the copy's last lines after its server is gone; a pipe a survivor still holds is not awaited
EXCERPT_LINES = 40

# The details field takes what the window's height leaves and scrolls on its own; the page never overflows.
_PAGE_CSS = """
.window { width: 100%; max-width: 720px; height: 100vh; display: flex; flex-direction: column;
  justify-content: center; text-align: left; }
.failure-details { box-sizing: border-box; flex: 0 1 auto; min-height: 4.5em; width: 100%; margin: 12px 0 0;
  padding: 8px 10px; resize: none; overflow: auto; overflow-wrap: anywhere; font-family: var(--font-mono, monospace);
  font-size: var(--type-meta, 12px); line-height: var(--line-meta, 1.35); color: var(--text-primary, CanvasText);
  background: var(--code-bg, Field); border: 1px solid var(--field-border, GrayText);
  border-radius: var(--radius-inner, 8px); }
.failure-actions { display: flex; gap: var(--space-2, 8px); margin-top: 12px; }
.failure-status:empty { display: none; }
"""

# The output's end in view; Open logs folder through the window's bridge; Copy details by selection, then the async
# clipboard where the engine offers one; a refusal leaves the details selected for the person's own copy.
_PAGE_SCRIPT = """(() => {
  const details = document.getElementById('details');
  const status = document.getElementById('status');
  details.scrollTop = details.scrollHeight;
  document.getElementById('open-logs').addEventListener('click', async () => {
    let answer = null;
    try { answer = await window.pywebview.api.open_logs_folder(); } catch (error) { answer = null; }
    status.textContent = answer && answer.ok ? '' : 'The logs folder did not open. Its path is above.';
  });
  document.getElementById('copy-details').addEventListener('click', async () => {
    details.focus();
    details.select();
    let copied = false;
    try { copied = document.execCommand('copy') === true; } catch (error) { copied = false; }
    if (!copied && navigator.clipboard && navigator.clipboard.writeText) {
      try { await navigator.clipboard.writeText(details.value); copied = true; } catch (error) { copied = false; }
    }
    if (!copied) { details.focus(); details.select(); }
    status.textContent = copied ? 'Details copied.'
      : 'Select and copy: this window could not copy the details, so they are selected.';
  });
})();"""


def log_hint(log_dir: Any) -> str:
    """The sentence naming the launcher's log by its real path (the Windows box shown before pywebview starts)."""
    return f"Check {pathlib.Path(log_dir) / 'launcher.log'} for details."


def _child_stream_encoding(environ: Any) -> str:
    """What the server's piped output is written in. Nothing sets it for the child, which inherits this launcher's
    environment and locale, so its interpreter's own rule answers the same here: ``PYTHONIOENCODING``, else UTF-8
    mode, else the locale's encoding (on Windows the ANSI code page: a pipe is no console)."""
    stated = str(environ.get("PYTHONIOENCODING") or "").partition(":")[0].strip()
    return stated or ("utf-8" if environ.get("PYTHONUTF8") == "1" else locale.getpreferredencoding(False))


@dataclass
class StartOutput:
    """One server start: its process, the copy that drains its pipe, and the bytes that copy read last."""

    proc: Any
    copier: Any
    tail: bytearray

    def last_lines(self) -> str:
        """The masked end of this start's output; "" when it wrote nothing, reading or masking failed, or the Settings
        values the mask hides could not be read. The kept tail is decoded whole, in the child's own encoding, and
        masked whole before any line of it is cut: the line the byte cap cut is dropped only then, so a key block whose
        opening line it holds keeps the framing its mask reads, and a wide encoding's two-byte line break is never
        split."""
        try:
            from ouroboros.process_logging import OUTPUT_TAIL_BYTES

            self.copier.join(timeout=COPY_SETTLE_SEC)
            data = bytes(self.tail)
            text = data.decode(_child_stream_encoding(os.environ), errors="replace")
            if not text.strip():
                return ""
            from ouroboros.redaction import redact_call_projection
            from ouroboros.secret_masking import _configured_secret_pairs

            lines = str(redact_call_projection(text).value).rstrip().splitlines()
            # The mask hides no Settings value when their inventory cannot be read (``configured_secret_values`` then
            # answers none). That read, made again after the mask's own, raises instead: no excerpt is shown.
            _configured_secret_pairs(strict=False)
            if len(data) >= OUTPUT_TAIL_BYTES and len(lines) > 1:  # the kept tail was cut: its first line is a part
                lines = lines[1:]  # of one, unless that line is all it holds (one line longer than the tail)
            return "\n".join(line.rstrip() for line in lines[-EXCERPT_LINES:]).strip("\n")
        except Exception:
            log.warning("The Startup Failed window shows no output: it could not be read or masked", exc_info=True)
            return ""


@dataclass(frozen=True)
class StartupFailure:
    """One start that never served: what its window, a headless launcher's stderr and "Copy details" say."""

    exit_code: Optional[int]
    version: str
    log_dir: pathlib.Path
    output: str = ""
    css: ClassVar[str] = _PAGE_CSS

    @classmethod
    def of(cls, start: Optional[StartOutput], exited: bool, version: Any, log_dir: Any) -> "StartupFailure":
        """``start``: the latest start's output (None when no copy ran). ``exited``: its server ended by itself
        before it served, so the exit code is its own, never one the launcher's stop caused."""
        code = getattr(getattr(start, "proc", None), "returncode", None) if exited else None
        return cls(code, str(version or ""), pathlib.Path(log_dir), start.last_lines() if start is not None else "")

    @property
    def what_failed(self) -> str:
        if self.exit_code is None:
            return "The local agent server did not become ready."
        if self.exit_code < 0:  # POSIX: the signal that ended it
            return f"The local agent server ended on signal {-self.exit_code} before it became ready."
        return f"The local agent server exited with code {self.exit_code} before it became ready."

    @property
    def details(self) -> str:
        """Plain text: a headless launcher's stderr, and what "Copy details" copies."""
        lines = [f"Ouroboros {self.version} failed to start." if self.version else "Ouroboros failed to start.",
                 self.what_failed, f"Launcher log: {self.log_dir / 'launcher.log'}",
                 f"Server output log: {self.log_dir / 'agent_stdout.log'}"]
        if self.output:
            lines += ["", "Last output from this start:", self.output]
        return "\n".join(lines)

    @property
    def page(self) -> str:
        """The window's body for ``standalone_page.window_page`` with ``css``: what failed, where the logs are, the
        details (the output's end in view) and the two commands."""
        details = self.details
        logs = " and ".join(html.escape(str(self.log_dir / name)) for name in ("launcher.log", "agent_stdout.log"))
        return (
            f"<h2>Ouroboros failed to start</h2><p>{html.escape(self.what_failed)}</p>"
            f'<p class="muted">Logs: {logs}</p>'
            f'<textarea id="details" class="failure-details" rows="{details.count(chr(10)) + 1}" readonly '
            f'spellcheck="false" aria-label="Details">{html.escape(details)}</textarea>'
            '<div class="failure-actions">'
            '<button type="button" class="btn btn-default" id="open-logs">Open logs folder</button>'
            '<button type="button" class="btn btn-default" id="copy-details">Copy details</button></div>'
            '<p class="muted failure-status" id="status" role="status"></p>'
            '<p class="muted">To try again, close this window and open Ouroboros again.</p>'
            f"<script>{_PAGE_SCRIPT}</script>"
        )


class FailurePageApi:
    """The window's bridge. pywebview exposes every public method of it, so this one is all the page can call."""

    def __init__(self, log_dir: Any) -> None:
        self._log_dir = pathlib.Path(log_dir)

    def open_logs_folder(self) -> dict:
        """Show the logs folder in the system's file manager."""
        try:
            open_path_external(self._log_dir)
            return {"ok": True}
        except Exception as exc:
            log.warning("The logs folder %s did not open: %s", self._log_dir, exc)
            return {"ok": False, "error": str(exc)}
