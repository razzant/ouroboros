from __future__ import annotations

import asyncio
import base64
import contextvars
import html as html_lib
import json
import mimetypes
import os
import pathlib
import re
import stat
from contextlib import nullcontext
from typing import Any, BinaryIO, Dict, Iterable, Optional

import httpx

from ..scripts.telegram_settings import (
    validate_telegram_api_base as _telegram_api_base,
    validate_telegram_files_dir as _telegram_files_dir,
    validate_telegram_proxy as _telegram_proxy,
)
from .telegram_i18n import Index
from .telegram_poll_binding import bot_id

# Telegram hard-caps a single sendMessage at 4096 UTF-16 code units.
_TELEGRAM_TEXT_LIMIT = 4096
_TABLE_MAX_ROWS = 30
_TABLE_MAX_COLUMNS = 6
_TABLE_MAX_CELL_CHARS = 24
# Match Ouroboros's existing per-photo transfer ceiling for every Telegram download.
_MAX_TELEGRAM_DOWNLOAD_BYTES = 10 * 1024 * 1024
# Outgoing document transport is independent of this integration's inbound cap.
_MAX_TELEGRAM_UPLOAD_BYTES = 50 * 1024 * 1024
_NOT_MODIFIED_PREFIX = "bad request: message is not modified"
# The Bot API's refusals of a rich message as such (its form, or a server older than the method), after which the
# ordinary form goes. Denied access (401, 403) and flood control (429) say nothing about the form.
_RICH_REFUSALS = frozenset({400, 404, 405, 413, 415, 422})
# A failure before any request byte could reach Telegram: connecting, a proxy's refused tunnel, a pool wait.
UNSENT_FAILURES = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError)


def _too_large(limit: int) -> str:
    """This bridge's own cap keeps its words; another limit (the group relay's) names its size."""
    if limit == _MAX_TELEGRAM_DOWNLOAD_BYTES:
        return "Telegram file exceeds the 10 MiB download limit."
    return f"Telegram file exceeds the {max(1, limit // (1024 * 1024))} MiB download limit."

# The requests that create or change a message in the owner's chat. Inside an outbound operation
# (lib/telegram_outbox.py, which sets OUTBOUND_JOURNAL around one mirrored event) each is one journaled part.
JOURNALED_METHODS = frozenset({
    "sendMessage", "sendRichMessage", "sendPhoto", "sendVideo", "sendDocument", "sendAudio", "editMessageText"})
OUTBOUND_JOURNAL: contextvars.ContextVar = contextvars.ContextVar("telegram_outbound_journal", default=None)


def replacing_request():
    """Scope the handler's fallback to the refused request it replaces, including every new chunk."""
    journal = OUTBOUND_JOURNAL.get()
    return journal.replacement() if journal is not None and not journal.probing else nullcontext()


def _u16len(value: str) -> int:
    """Return Telegram's text length: UTF-16 code units, not code points."""
    return len(value.encode("utf-16-le", "surrogatepass")) // 2


def _take_u16_prefix(value: str, budget: int) -> tuple[str, str]:
    """Split value at a UTF-16-unit boundary without bisecting a code point."""
    used = 0
    index = 0
    while index < len(value):
        width = 2 if ord(value[index]) > 0xFFFF else 1
        if used + width > budget:
            break
        used += width
        index += 1
    return value[:index], value[index:]


def _clip_u16(text: str, units: int, *, content: bool = False) -> str:
    """Cut at a character boundary. A preview (content=True) adds its ellipsis outside the budget."""
    if units <= 0:
        return ""
    if _u16len(text) <= units:
        return text
    return _take_u16_prefix(text, units if content else units - 1)[0] + "…"


class TelegramRequestRejected(RuntimeError):
    """Telegram returned an explicit negative API response; ``retry_after`` is its flood-control wait (429).
    ``missing_reply``: Telegram refused a strict native anchor because that message is gone."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 0,
        plain_retry_safe: bool = False,
        retry_after: int = 0,
        missing_reply: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code or 0)
        self.plain_retry_safe = bool(plain_retry_safe)
        self.retry_after = max(0, int(retry_after or 0))
        self.missing_reply = bool(missing_reply)

    @property
    def transient(self) -> bool:
        return self.status_code == 429 or self.status_code >= 500

    @property
    def unsent(self) -> bool:
        """A 4xx answer created no message; a 5xx may follow a message Telegram already created."""
        return 0 < self.status_code < 500


class TelegramTransportError(RuntimeError):
    """Telegram could not return a trustworthy API response yet.

    ``unsent`` is True only for a failure before any request byte could reach Telegram (connecting, a
    proxy's refused tunnel, a pool wait); a broken or slow answer, a reset or an unreadable body may follow
    a message Telegram already created, so it stays False: such a request is never sent again as new.
    """

    def __init__(self, message: str, *, unsent: bool = False, cause: str = "") -> None:
        super().__init__(message)
        self.unsent = bool(unsent)
        self.cause = str(cause or "")  # the transport's own failure class, for status and logs


class TelegramDownloadTooLarge(RuntimeError):
    """A download stopped at this integration's inbound cap: the file is larger than it accepts."""


class TelegramFileReadTimeout(RuntimeError):
    """A read timeout of the HTTP GET for an already resolved file path."""


class TelegramFileRefused(RuntimeError):
    """The file server answered without the file (``status_code``, e.g. 404 once a getFile path expired)."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"Telegram file download returned HTTP {status_code}")
        self.status_code = int(status_code)


class TelegramTokenMissing(ValueError):
    """No bot token is accepted: there is nothing to send with, which is a wait and never a failure."""


class TelegramBindingChanged(RuntimeError):
    """The accepted bot token changed after this client was built, so it makes no further request; a request whose
    failure arrives after the change ends the same way, never as a failure of the token now in force.

    ``accepted`` counts the requests of this client Telegram accepted (an ``ok`` answer; a refusal is not
    one): those parts stay as they are, and a caller never sends them, or the rest, again through another
    token's client. Broad fallbacks re-raise it instead of trying another form of the same request.
    """

    def __init__(self, accepted: int = 0, *, unsent: bool = True) -> None:
        super().__init__("The Telegram bot token changed; this operation stopped before its next request.")
        self.accepted = int(accepted)
        self.unsent = bool(unsent)  # False: the request in flight at the change may have been delivered


# Shared degraded-transport pacing contract for the poller, notifier and outbox loops:
# the first retry waits TELEGRAM_RETRY_INITIAL_SEC and each further consecutive
# failure doubles the wait monotonically up to TELEGRAM_RETRY_MAX_SEC; any
# successful API round resets the wait to the initial value.
TELEGRAM_RETRY_INITIAL_SEC = 5
TELEGRAM_RETRY_MAX_SEC = 60


def _retry_after(payload: Dict[str, Any]) -> int:
    """Telegram's flood-control wait in whole seconds (``parameters.retry_after``); 0 when absent."""
    parameters = payload.get("parameters")
    try:
        return max(0, int(parameters.get("retry_after") or 0)) if isinstance(parameters, dict) else 0
    except (TypeError, ValueError):
        return 0


def next_telegram_retry_delay(current: float) -> float:
    """Next monotone backoff step after one more consecutive transient failure."""
    return min(max(float(current), TELEGRAM_RETRY_INITIAL_SEC) * 2, TELEGRAM_RETRY_MAX_SEC)


def is_transient_telegram_error(exc: BaseException) -> bool:
    """Whether *exc* is a typed transient Telegram failure worth retrying."""
    if isinstance(exc, TelegramTransportError):
        return True
    return isinstance(exc, TelegramRequestRejected) and exc.transient


def _chunk_raw_text(text: str, limit: int = _TELEGRAM_TEXT_LIMIT) -> list[str]:
    """Split raw text into <=limit UTF-16-unit pieces on line/space boundaries."""
    if _u16len(text) <= limit:
        return [text]
    chunks: list[str] = []
    buf = ""
    for line in text.split("\n"):
        while _u16len(line) > limit:
            # A single very long line: break on the last space within the window,
            # else hard-cut at the limit.
            prefix, remainder = _take_u16_prefix(line, limit)
            cut = prefix.rfind(" ")
            if cut > 0:
                piece = line[:cut]
                line = line[cut:].lstrip(" ")
            else:
                piece = prefix
                line = remainder
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(piece)
        candidate = f"{buf}\n{line}" if buf else line
        if _u16len(candidate) > limit:
            if buf:
                chunks.append(buf)
            buf = line
        else:
            buf = candidate
    if buf:
        chunks.append(buf)
    return chunks or [""]


def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _split_table_row(line: str) -> list[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith(r"\|"):
        row = row[:-1]
    cells: list[str] = []
    current: list[str] = []
    escaped = False
    for char in row:
        if char == "|" and not escaped:
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        if char == "\\" and not escaped:
            escaped = True
        else:
            escaped = False
    cells.append("".join(current).strip())
    return [cell.replace(r"\|", "|") for cell in cells]


def _is_table_delimiter(line: str, header: str) -> bool:
    cells = _split_table_row(line)
    return (
        "|" in line
        and len(cells) == len(_split_table_row(header))
        and all(re.fullmatch(r":?-+:?", cell) for cell in cells)
    )


def _is_non_code_indent(line: str) -> bool:
    """Return whether CommonMark treats the line as non-code indentation."""
    columns = 0
    for char in line:
        if char == " ":
            columns += 1
        elif char == "\t":
            columns += 4 - (columns % 4)
        else:
            break
        if columns >= 4:
            return False
    return True


def _is_table_start(header_line: str, delimiter_line: str) -> bool:
    return (
        _is_non_code_indent(header_line)
        and "|" in header_line
        and _is_table_delimiter(delimiter_line, header_line)
    )


def _truncate_table_cell(cell: str) -> str:
    if len(cell) <= _TABLE_MAX_CELL_CHARS:
        return cell
    return cell[: _TABLE_MAX_CELL_CHARS - 1] + "…"


def _table_html(lines: list[str]) -> str:
    rows = [_split_table_row(lines[0])]
    rows.extend(_split_table_row(line) for line in lines[2:])
    column_count = min(max((len(row) for row in rows), default=0), _TABLE_MAX_COLUMNS)
    truncated = len(rows) > _TABLE_MAX_ROWS or any(len(row) > _TABLE_MAX_COLUMNS for row in rows)
    visible_rows = rows[:_TABLE_MAX_ROWS]
    normalized: list[list[str]] = []
    for row in visible_rows:
        normalized.append(
            [_truncate_table_cell(row[index] if index < len(row) else "") for index in range(column_count)]
        )
    widths = [
        max(3, max((len(row[index]) for row in normalized), default=0))
        for index in range(column_count)
    ]

    def render(row: list[str]) -> str:
        return " | ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)).rstrip()

    grid: list[str] = []
    if normalized:
        grid.append(render(normalized[0]))
        grid.append("-+-".join("-" * width for width in widths))
        grid.extend(render(row) for row in normalized[1:])
    if truncated:
        grid.append("…table truncated")
    return f"<pre>{_escape_html(chr(10).join(grid))}</pre>"


def _replace_gfm_tables(text: str, pre_placeholder_map: dict[str, str]) -> str:
    lines = text.splitlines(keepends=True)
    output: list[str] = []
    index = 0
    while index < len(lines):
        body = lines[index].rstrip("\r\n")
        if (
            index + 1 < len(lines)
            and _is_table_start(body, lines[index + 1].rstrip("\r\n"))
        ):
            end = index + 2
            while end < len(lines):
                candidate = lines[end].rstrip("\r\n")
                if not candidate.strip() or "|" not in candidate:
                    break
                end += 1
            placeholder = f"\x00PRE{len(pre_placeholder_map)}\x00"
            pre_placeholder_map[placeholder] = _table_html(
                [line.rstrip("\r\n") for line in lines[index:end]]
            )
            newline = "\n" if lines[end - 1].endswith(("\n", "\r")) else ""
            output.append(placeholder + newline)
            index = end
            continue
        output.append(lines[index])
        index += 1
    return "".join(output)


# A saved chat row's address (`row:<chat>@<ts>#<hex>`) as a Markdown link's destination: bare or in angle brackets,
# with the title a link may carry. An inline code span as this conversion formats one: a line's text between two
# runs of as many backticks. And what a link label reads past: a fenced block and a code span as the app reads one,
# over a line's end too but never a blank line or a fence (both literal, a link inside them too), an escaped
# character, a bracket, and the blank line that ends its paragraph.
_ROW = r"row:-?\d+@[^\s#<>)]*#[0-9a-f]{12,64}"
_ROW_TARGET = re.compile(rf"""\(\s*(?:<{_ROW}>|{_ROW})(?:\s+(?:"[^"]*"|'[^']*'|\([^()]*\)))?\s*\)""")
_CODE_SPAN = r"(?<!`)(`+)(?!`)([^\n]*?)(?<!`)\1(?!`)"
_LABEL_MARK = re.compile(r"```[\s\S]*?```|(?<!`)(`+)(?!`)(?:[^\n]|\n(?![ \t]*(?:\n|```|\x00PRE)))*?(?<!`)\1(?!`)"
                         r"|\\.|[\[\]]|\n[ \t]*\n")


def row_link_words(text: str) -> str:
    """Each link to a saved chat row in Markdown ``text`` as its words: it opens only in the app. A link is read as
    the app's Markdown reads one: its label's brackets pair one level deep, an escaped one and a code span are its
    text, it may wrap a line, and a link inside a label is a link too. Code keeps its text, a fenced block as
    ``markdown_to_telegram_html`` protects one."""
    cuts: list[tuple[int, int]] = []  # each link's `[` and its `](address)`: what stays is its words
    opened: list[list[int]] = []  # an opener not paired yet: where it stands, how deep the pairs inside it go
    read = 0
    for mark in _LABEL_MARK.finditer(text):
        if mark.start() < read:
            continue
        if mark.group() == "[":
            opened.append([mark.start(), 0])
        elif mark.group().isspace():
            opened.clear()
        elif mark.group() == "]" and opened:
            start, depth = opened.pop()
            if opened:
                opened[-1][1] = max(opened[-1][1], depth + 1)
            target = depth < 2 and _ROW_TARGET.match(text, mark.end())
            if target:
                cuts += [(start, start + 1), (mark.start(), target.end())]
                read = target.end()
    out, kept = [], 0
    for start, end in sorted(cuts):
        out.append(text[kept:start])
        kept = end
    return "".join(out) + text[kept:]


def markdown_to_telegram_html(text: str) -> str:
    """Convert standard rich Markdown text into Telegram-compliant HTML syntax."""
    if not text:
        return text

    # Placeholder dictionaries
    pre_placeholder_map: dict[str, str] = {}
    code_placeholder_map: dict[str, str] = {}
    literal_placeholder_map: dict[str, str] = {}

    # 1. Protect fenced blocks before table detection and inline formatting.
    def replace_pre(match: re.Match) -> str:
        code_content = match.group(1)
        placeholder = f"\x00PRE{len(pre_placeholder_map)}\x00"
        pre_placeholder_map[placeholder] = f"<pre>{_escape_html(code_content)}</pre>"
        return placeholder

    text = re.sub(
        r"```(?:[A-Za-z0-9_-]*[ \t]*\r?\n)?(.*?)```",
        replace_pre,
        text,
        flags=re.DOTALL,
    )

    # 2. Preserve supported LaTeX delimiters as literal text. Placeholders keep
    # emphasis and link regexes from interpreting math source.
    def replace_literal(match: re.Match) -> str:
        placeholder = f"\x00LITERAL{len(literal_placeholder_map)}\x00"
        literal_placeholder_map[placeholder] = _escape_html(match.group(0))
        return placeholder

    text = re.sub(r"\$\$(.+?)\$\$", replace_literal, text, flags=re.DOTALL)
    text = re.sub(r"\\\((.+?)\\\)", replace_literal, text, flags=re.DOTALL)
    text = re.sub(r"\\\[(.+?)\\\]", replace_literal, text, flags=re.DOTALL)

    # 3. A link to a saved chat row opens only in the app: here it reads as its words, in a table's cell too.
    # Then convert GFM pipe tables to bounded monospace grids, and escape all remaining literal HTML.
    text = row_link_words(text)
    text = _replace_gfm_tables(text, pre_placeholder_map)
    text = _escape_html(text)

    # 4. Extract inline code blocks.
    def replace_code(match: re.Match) -> str:
        inner = match.group(2)
        if inner[:1] == inner[-1:] == " " and inner.strip(" "):  # the padding a span holding a backtick is written with
            inner = inner[1:-1]
        placeholder = f"\x00CODE{len(code_placeholder_map)}\x00"
        code_placeholder_map[placeholder] = f"<code>{inner}</code>"
        return placeholder

    text = re.sub(_CODE_SPAN, replace_code, text)

    # 5. Headers, task lists, and ordinary list formatting line-by-line.
    lines = []
    for line in text.split("\n"):
        header_match = re.match(r"^(\s*)#{1,6}\s+(.+)$", line)
        if header_match:
            indent = header_match.group(1) or ""
            content = header_match.group(2)
            lines.append(f"{indent}<b>{content}</b>")
        else:
            task_match = re.match(r"^(\s*)(?:[-*+]|\d+\.)\s+\[([ xX])\]\s+(.+)$", line)
            if task_match:
                glyph = "☑" if task_match.group(2).lower() == "x" else "☐"
                lines.append(f"{task_match.group(1)}{glyph} {task_match.group(3)}")
                continue
            # Replace starting list bullet * or - with •
            bullet_match = re.match(r"^(\s*)[*-]\s+(.+)$", line)
            if bullet_match:
                lines.append(f"{bullet_match.group(1)}• {bullet_match.group(2)}")
            else:
                lines.append(line)
    text = "\n".join(lines)

    # 6. Bold and Italic replacing outside of protected blocks.
    # Asterisk patterns match anywhere — `**bold**` and `*italic*` are unambiguous.
    # Underscore patterns require non-word context on both sides so identifiers
    # like `chat_id`, `state_dir`, `OUROBOROS_MODEL` inside bold spans do NOT
    # trigger spurious italic wraps that cross outer tag boundaries (which
    # would produce malformed nested HTML and a Telegram 400 Bad Request).
    text = re.sub(r"\*\*\*(.+?)\*\*\*", r"<b><i>\1</i></b>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\w)__(?=\S)([^_\n]+?)(?<=\S)__(?!\w)", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"(?<!\w)_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)", r"<i>\1</i>", text)

    # 7. Links [text](url) -> <a href="url">text</a>. A label's brackets pair inside it, one level deep as Markdown
    # reads them, never with a later link's. A saved row's address still here is text Markdown reads literally (its
    # opener escaped, its label deeper): it stays as written, never an anchor.
    text = re.sub(r"\[((?:\\.|[^\[\]\\\n]|\[(?:\\.|[^\[\]\\\n])*\])*)\]\((.*?)\)",
                  lambda link: link.group(0) if re.match(rf"\s*(?:&lt;)?{_ROW}", link.group(2))
                  else f'<a href="{link.group(2)}">{link.group(1)}</a>', text)

    # 8. Reconstruct protected blocks (longest placeholder first prevents
    # substring prefix collisions such as PLACEHOLDER1/PLACEHOLDER10).
    placeholders = sorted(
        [
            *pre_placeholder_map.items(),
            *code_placeholder_map.items(),
            *literal_placeholder_map.items(),
        ],
        key=lambda item: len(item[0]),
        reverse=True,
    )
    for _ in range(len(placeholders) + 1):
        reconstructed = text
        for placeholder, replacement in placeholders:
            reconstructed = reconstructed.replace(placeholder, replacement)
        if reconstructed == text:
            break
        text = reconstructed

    # Telegram rejects NUL bytes even without parse mode. Remove any source NUL
    # or unresolved sentinel defensively before this text reaches a send path.
    text = text.replace("\x00", "")

    return text


def _markdown_blocks(text: str) -> list[str]:
    """Split markdown without bisecting fenced, table, or quote blocks."""
    lines = text.splitlines(keepends=True)
    blocks: list[str] = []
    index = 0

    def body(at: int) -> str:
        return lines[at].rstrip("\r\n")

    def starts_special(at: int) -> bool:
        if re.match(r"^\s*```", body(at)) or re.match(r"^\s*>", body(at)):
            return True
        return (
            at + 1 < len(lines)
            and _is_table_start(body(at), body(at + 1))
        )

    while index < len(lines):
        start = index
        if re.match(r"^\s*```", body(index)):
            index += 1
            while index < len(lines):
                closing = bool(re.match(r"^\s*```\s*$", body(index)))
                index += 1
                if closing:
                    break
        elif (
            index + 1 < len(lines)
            and _is_table_start(body(index), body(index + 1))
        ):
            index += 2
            while index < len(lines) and body(index).strip() and "|" in body(index):
                index += 1
        elif re.match(r"^\s*>", body(index)):
            index += 1
            while index < len(lines) and re.match(r"^\s*>", body(index)):
                index += 1
        elif not body(index).strip():
            index += 1
            while index < len(lines) and not body(index).strip():
                index += 1
        else:
            index += 1
            while index < len(lines) and body(index).strip() and not starts_special(index):
                index += 1
        blocks.append("".join(lines[start:index]))
    return blocks or [""]


_HTML_TOKEN_RE = re.compile(r"<[^>]+>|&(?:#[0-9]+|#x[0-9A-Fa-f]+|[A-Za-z]+);|\s|[^\s<&]+|[<&]")
_HTML_TAG_RE = re.compile(r"</?([A-Za-z0-9]+)")


def _split_html_balanced(value: str, limit: int = _TELEGRAM_TEXT_LIMIT) -> list[str]:
    """Split one oversized HTML block while closing and reopening active tags."""
    chunks: list[str] = []
    current = ""
    stack: list[tuple[str, str]] = []

    def suffix(active_stack: list[tuple[str, str]]) -> str:
        return "".join(f"</{name}>" for name, _opening in reversed(active_stack))

    def closing_suffix() -> str:
        return suffix(stack)

    def reopen_prefix() -> str:
        return "".join(opening for _name, opening in stack)

    def flush() -> None:
        nonlocal current
        if current:
            chunks.append(current + closing_suffix())
        current = reopen_prefix()

    def append_slices(raw: str) -> None:
        while raw:
            piece, raw = _take_u16_prefix(raw, limit)
            if not piece:
                piece, raw = raw[0], raw[1:]
            chunks.append(piece)

    def hard_reset() -> None:
        nonlocal current
        payload = current + closing_suffix()
        if payload:
            if _u16len(payload) <= limit:
                chunks.append(payload)
            else:
                append_slices(payload)
        current = ""
        stack.clear()

    tokens = _HTML_TOKEN_RE.findall(value)
    iterations = 0
    for token_index, token in enumerate(tokens):
        iterations += 1
        if iterations > 200_000:
            hard_reset()
            append_slices("".join(tokens[token_index:]))
            return chunks or [""]

        tag_match = _HTML_TAG_RE.match(token) if token.startswith("<") else None
        if tag_match:
            name = tag_match.group(1).lower()
            is_close = token.startswith("</")
            output = token
            if is_close:
                matching_index = next(
                    (index for index in range(len(stack) - 1, -1, -1) if stack[index][0] == name),
                    None,
                )
                if matching_index is None:
                    output = _escape_html(token)
                    projected_stack = list(stack)
                else:
                    intervening = stack[matching_index + 1 :]
                    output = suffix(intervening) + token + "".join(
                        opening for _tag, opening in intervening
                    )
                    projected_stack = stack[:matching_index] + intervening
            elif token.endswith("/>"):
                projected_stack = list(stack)
            else:
                projected_stack = stack + [(name, token)]

            projected_suffix = suffix(projected_stack)
            projected_length = _u16len(current) + _u16len(output) + _u16len(projected_suffix)
            if projected_length > limit and current != reopen_prefix():
                flush()
                projected_length = _u16len(current) + _u16len(output) + _u16len(projected_suffix)
            if projected_length > limit:
                hard_reset()
                append_slices(_escape_html(token))
                continue
            current += output
            stack[:] = projected_stack
            continue

        remaining = token
        while remaining:
            iterations += 1
            if iterations > 200_000:
                hard_reset()
                append_slices(remaining + "".join(tokens[token_index + 1 :]))
                return chunks or [""]

            available = limit - _u16len(current) - _u16len(closing_suffix())
            if available <= 0:
                flush()
                available = limit - _u16len(current) - _u16len(closing_suffix())
                if available <= 0:
                    hard_reset()
                    append_slices(remaining)
                    remaining = ""
                    break
            if _u16len(remaining) <= available:
                current += remaining
                break
            if remaining.startswith("&") and remaining.endswith(";"):
                flush()
                if _u16len(remaining) > limit - _u16len(current) - _u16len(closing_suffix()):
                    hard_reset()
                    append_slices(_escape_html(remaining))
                    remaining = ""
                continue
            piece, remaining = _take_u16_prefix(remaining, available)
            if not piece:
                hard_reset()
                append_slices(remaining)
                remaining = ""
                break
            current += piece
            flush()
    if current:
        chunks.append(current + closing_suffix())
    return chunks or [""]


def markdown_to_telegram_chunks(text: str, limit: int = _TELEGRAM_TEXT_LIMIT) -> list[str]:
    """Convert markdown block-by-block, then pack balanced Telegram HTML."""
    return _pack_html(map(markdown_to_telegram_html, _markdown_blocks(text)), limit)


def _pack_html(blocks: Iterable[str], limit: int) -> list[str]:
    """Converted blocks as messages: as many whole ones as fit, one that is larger split with its tags balanced."""
    chunks: list[str] = []
    buffer = ""

    def append_visible(chunk: str) -> None:
        if _telegram_html_to_plain(chunk).strip():
            chunks.append(chunk)

    for converted in blocks:
        if _u16len(converted) > limit:
            if buffer:
                append_visible(buffer)
                buffer = ""
            for chunk in _split_html_balanced(converted, limit):
                append_visible(chunk)
        elif _u16len(buffer) + _u16len(converted) <= limit:
            buffer += converted
        else:
            if buffer:
                append_visible(buffer)
            buffer = converted
    if buffer:
        append_visible(buffer)
    return chunks


def _telegram_html_to_plain(value: str) -> str:
    return html_lib.unescape(re.sub(r"<[^>]+>", "", value))


def message_chunks(text: str, parse_mode: str = "HTML", *, limit: int = _TELEGRAM_TEXT_LIMIT) -> list[str]:
    """The Telegram messages ``send_message`` sends for ``text``, blank parts dropped."""
    source = str(text or "")
    if parse_mode != "HTML":
        return [chunk for chunk in _chunk_raw_text(source, limit) if chunk.strip()]
    return [chunk for chunk in markdown_to_telegram_chunks(source, limit) if _telegram_html_to_plain(chunk).strip()]


def _sent_id(payload: Dict[str, Any]) -> int:
    try:
        return int((payload.get("result") or {}).get("message_id") or 0)
    except (TypeError, ValueError):
        return 0


def _settles(response: httpx.Response, payload: Dict[str, Any], chat_id: Any) -> bool:
    """Whether an answer agrees with itself on what became of its message: the Bot API's own refusal (a bare HTTP
    status may be a proxy's), a server's failure, or the message with its id. Any other may follow a message already
    sent, so neither another form goes after it nor is its id remembered. The code is read as written: one that is no
    integer, or stands beside a message, settles nothing; a refusal without one takes the HTTP status. A message may
    come as its id alone, but a ``chat`` it does name must be the one asked for."""
    if response.status_code >= 500:
        return True
    result, code = payload.get("result"), payload.get("error_code", response.status_code)
    if payload.get("ok") is True:
        message_id = result.get("message_id") if isinstance(result, dict) else None
        if isinstance(result, dict) and "chat" in result:
            chat = result["chat"]
            named = chat.get("id") if isinstance(chat, dict) else None
            if type(named) is not int or str(named) != str(chat_id):
                return False
        return response.is_success and "error_code" not in payload and type(message_id) is int and message_id > 0
    if payload.get("ok") is not False or result is not None or type(code) is not int:
        return False
    return code >= 400 if response.is_success else code == response.status_code >= 400


class TelegramClient:
    # While ``send_rich_parts`` sends: every answer must settle its message, and the journal marks the operation.
    native_tables = False

    def __init__(self, token: str, *, trust_env: bool = False, proxy: Optional[str] = None,
                 on_message=None, reply_to_message_id: int = 0, strict_reply: bool = False,
                 reply_fallback_id: int = 0, on_reply_changed=None,
                 api_base_url: Optional[str] = None, files_dir: Optional[str] = None, binding=None,
                 generation: Optional[int] = None, origin_label: str = ""):
        # A client of the bridge's accepted token (lib/telegram_token.py) is one identity: the token and
        # generation of ONE snapshot (the caller's, which also chose its bot-specific references, or taken
        # here). A binding that moved on since makes it refuse its next request, never switch tokens.
        self._binding, self.generation, self.accepted = binding, 0, 0
        if binding is not None:
            if generation is None:
                token, generation = binding.snapshot()
            self.generation = int(generation)
        self.token = str(token or "").strip()
        # The bot this client speaks as, fixed with its token: every id it reads or sends is this bot's.
        self.bot_id = bot_id(self.token)
        self.trust_env = bool(trust_env)
        # One observer per mirrored host row, called for EVERY confirmed part,
        # including media and edits. A later chunk failure cannot erase earlier ids.
        self.on_message = on_message
        self.origin_label = str(origin_label or "")
        self.reply_to_message_id = int(reply_to_message_id)
        # An exact Reply's turn: Telegram must keep the anchor (or refuse); its journal keeps the one
        # fallback and tells ``on_reply_changed`` when it is taken (lib/telegram_outbox.py).
        self.strict_reply, self.reply_fallback_id = bool(strict_reply), int(reply_fallback_id or 0)
        self.on_reply_changed = on_reply_changed
        if not self.token:
            raise TelegramTokenMissing("TELEGRAM_BOT_TOKEN is missing")
        # An explicit proxy replaces ambient proxies for these calls only. With the default
        # base the target stays https://api.telegram.org, so TLS runs end to end through the
        # tunnel: the proxy sees the host, never the token-bearing path, and redirects are
        # never followed. A TELEGRAM_API_BASE origin serves the same Bot API from the owner's
        # server with that origin's own transport security; files_dir is a --local store.
        self.proxy = _telegram_proxy(proxy)
        base = _telegram_api_base(api_base_url)
        self.api_base = f"{base}/bot{self.token}"
        self.file_base = f"{base}/file/bot{self.token}"
        self.files_dir = _telegram_files_dir(files_dir)

    def check_binding(self) -> None:
        """Before each request: after a token change this client asks Telegram nothing more."""
        if self._binding is not None and not self._binding.current(self.generation):
            raise TelegramBindingChanged(self.accepted)

    def origin_prefix(self, parse_mode: str = "") -> str:
        """The source label's own line; a name is literal text, never Markdown/HTML supplied by a task."""
        if not self.origin_label:
            return ""
        return (f"<i>{html_lib.escape(self.origin_label)}</i>" if parse_mode == "HTML" else self.origin_label) + "\n"

    @property
    def text_limit(self) -> int:
        return _TELEGRAM_TEXT_LIMIT - _u16len(self.origin_prefix("HTML"))

    async def media_caption(self, chat_id: int, caption: str) -> str:
        """The caption its media carries. Telegram takes 1024 units of it as shown, its origin's line included: a longer
        one goes whole as its own message first, once, ahead of any format fallback."""
        text_first = _u16len(_telegram_html_to_plain(self.origin_prefix("HTML") + markdown_to_telegram_html(caption))) > 1024
        if (journal := OUTBOUND_JOURNAL.get()) is not None:
            text_first = journal.text_goes_first(chat_id, text_first)
        if text_first:
            await self.send_message(chat_id, caption)
            return ""
        return caption

    def _failed(self, failure: Exception) -> Exception:
        """What a failed request raises: its own failure while this client's token is in force. Once the binding
        moved on, any failure (a refusal, a broken transport, an unreadable answer) belongs to the replaced token,
        so it ends as the typed change with the parts Telegram accepted, never as a failure of the token now in force."""
        if self._binding is not None and not self._binding.current(self.generation):
            return TelegramBindingChanged(self.accepted, unsent=bool(getattr(failure, "unsent", False)))
        return failure

    async def call(self, method: str, *, data: Optional[dict] = None, files: Optional[dict] = None, timeout: int = 30) -> Dict[str, Any]:
        """One Bot API request; inside an outbound operation a message request is that operation's next part."""
        journal = OUTBOUND_JOURNAL.get()
        if journal is not None and method in JOURNALED_METHODS:
            return await journal.call(self, method, data=data, files=files, timeout=timeout)
        return await self.request(method, data=data, files=files, timeout=timeout)

    async def request(self, method: str, *, data: Optional[dict] = None, files: Optional[dict] = None,
                      timeout: int = 30) -> Dict[str, Any]:
        """The request itself, never journaled: what ``call`` and an operation's part send."""
        self.check_binding()
        method_text = str(method or "")
        safe_method = method_text if re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,63}", method_text) else "request"
        if self.origin_label and method_text in {"sendMessage", "editMessageText", "sendPhoto", "sendVideo", "sendDocument", "sendAudio"}:
            data = dict(data or {})
            mode = str(data.get("parse_mode") or "")
            prefix = self.origin_prefix(mode)
            field = "text" if method_text in {"sendMessage", "editMessageText"} else "caption"
            body = str(data.get(field) or "")
            data[field] = prefix.rstrip() if not body else prefix + body
        if method_text == "sendRichMessage":  # its label is a block of its own, its anchor a JSON field
            data = dict(data or {})
            if self.origin_label:
                data["rich_message"] = json.dumps({
                    "html": f"<p>{self.origin_prefix('HTML').rstrip()}</p>" + json.loads(data["rich_message"])["html"],
                }, ensure_ascii=False)
            if self.reply_to_message_id:
                data["reply_parameters"] = json.dumps({"message_id": self.reply_to_message_id,
                                                       "allow_sending_without_reply": not self.strict_reply})
        if self.reply_to_message_id and method_text in {"sendMessage", "sendPhoto", "sendVideo", "sendDocument", "sendAudio"}:
            data = {**(data or {}), "reply_to_message_id": self.reply_to_message_id,
                    "allow_sending_without_reply": not self.strict_reply}
        response = await self._post(method_text, safe_method, data, files, timeout)
        try:
            payload = response.json()
        except ValueError:
            raise self._failed(TelegramTransportError(
                f"Telegram API returned invalid JSON during {safe_method}."
            )) from None
        if not isinstance(payload, dict):
            raise self._failed(TelegramTransportError(
                f"Telegram API returned an invalid response during {safe_method}."
            ))
        try:
            api_status = int(payload.get("error_code") or response.status_code)
        except (TypeError, ValueError):
            api_status = response.status_code
        description = str(payload.get("description") or "").strip()
        missing_reply = api_status == 400 and description.casefold() in {
            "bad request: message to be replied not found", "bad request: reply message not found"}
        if self.native_tables and not _settles(response, payload, (data or {}).get("chat_id")):
            raise self._failed(TelegramTransportError(f"Telegram did not confirm what became of {safe_method}."))
        other_form = {"sendMessage": {400}, "sendRichMessage": _RICH_REFUSALS}.get(safe_method, ())
        if safe_method == "editMessageText" and description.casefold().startswith(_NOT_MODIFIED_PREFIX):
            self._observe_message(data, data)
            # Preserve the one benign signal callers rely on without forwarding
            # Telegram's free-form suffix (which may echo the token-bearing URL).
            raise TelegramRequestRejected(
                "Telegram API editMessageText: message is not modified.",
                status_code=response.status_code,
            )
        if response.status_code >= 400:
            raise self._failed(TelegramRequestRejected(
                f"Telegram API {safe_method} returned HTTP {response.status_code}.",
                status_code=response.status_code,
                plain_retry_safe=response.status_code in other_form and not missing_reply,
                retry_after=_retry_after(payload), missing_reply=missing_reply,
            ))
        if not payload.get("ok"):
            raise self._failed(TelegramRequestRejected(
                f"Telegram API rejected {safe_method}.",
                status_code=api_status,
                plain_retry_safe=api_status in other_form and not missing_reply,
                retry_after=_retry_after(payload), missing_reply=missing_reply,
            ))
        self.accepted += 1
        self._observe_message(data, payload.get("result"))
        return payload

    async def _post(self, method_text: str, safe_method: str, data, files, timeout) -> httpx.Response:
        """The one HTTP exchange of a Bot API request; a transport failure raises typed (``unsent`` only when no
        byte could have reached Telegram), a failure after a token change as the change."""
        try:
            # trust_env trades ambient-proxy/SSL_CERT isolation for a proxy-routed install's
            # only egress; decided once by the caller via net_transport.env_proxies_configured.
            async with httpx.AsyncClient(
                timeout=timeout, trust_env=self.trust_env, proxy=self.proxy, follow_redirects=False,
            ) as client:
                self.check_binding()  # entering the transport may yield: the request itself starts only here
                return await client.post(f"{self.api_base}/{method_text}", data=data, files=files)
        except httpx.TimeoutException as exc:
            raise self._failed(TelegramTransportError(f"Telegram API timed out during {safe_method}.",
                                                      unsent=isinstance(exc, UNSENT_FAILURES),
                                                      cause=type(exc).__name__)) from None
        except httpx.HTTPError as exc:
            raise self._failed(TelegramTransportError(
                f"Telegram API transport failed during {safe_method} ({type(exc).__name__}).",
                unsent=isinstance(exc, UNSENT_FAILURES), cause=type(exc).__name__,
            )) from None

    async def raw_request(self, method: str, *, data: Optional[dict] = None, files: Optional[dict] = None,
                          timeout: int = 30) -> tuple[int, Optional[Dict[str, Any]]]:
        """One request as Telegram answered it: its HTTP status and JSON object (None when the body is none), for
        the group relay (lib/telegram_group_feed.py), which passes provider answers on. No label, no anchor, no
        journal; failures raise as in ``request``."""
        self.check_binding()
        method_text = str(method or "")
        safe_method = method_text if re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,63}", method_text) else "request"
        response = await self._post(method_text, safe_method, data, files or None, timeout)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        return response.status_code, payload if isinstance(payload, dict) else None

    def _observe_message(self, data, result) -> None:
        """Only a returned Message (or an unchanged edit) proves its Telegram id."""
        if self.on_message is None or not isinstance(result, dict):
            return
        chat_id = (data or {}).get("chat_id")
        message_id = result.get("message_id")
        if chat_id is not None and message_id:
            self.on_message(int(chat_id), int(message_id))

    async def _download_bytes(self, file_path: str, limit: Optional[int] = None) -> bytes:
        """A getFile path's bytes, at most ``limit`` (this bridge's own cap unless the group relay names the
        connector's): over HTTP, else from a --local server's store."""
        limit = _MAX_TELEGRAM_DOWNLOAD_BYTES if limit is None else int(limit)
        self.check_binding()
        try:
            async with httpx.AsyncClient(
                timeout=30, trust_env=self.trust_env, proxy=self.proxy, follow_redirects=False,
            ) as client:
                self.check_binding()
                async with client.stream("GET", f"{self.file_base}/{file_path}") as response:
                    if response.status_code != 200:
                        raise TelegramFileRefused(response.status_code)
                    try:
                        announced = int(response.headers.get("content-length", ""))
                    except (TypeError, ValueError):
                        announced = None
                    if announced is not None and announced > limit:
                        raise TelegramDownloadTooLarge(_too_large(limit))
                    content = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(content) + len(chunk) > limit:
                            raise TelegramDownloadTooLarge(_too_large(limit))
                        content.extend(chunk)
                    # HTTPX checks wire framing; this also checks the assembled identity body.
                    if (announced is not None and response.headers.get("content-encoding", "identity").lower()
                            == "identity" and len(content) != announced):
                        raise RuntimeError("Telegram file download length does not match HTTP Content-Length.")
        except httpx.ReadTimeout:
            raise self._failed(TelegramFileReadTimeout("Telegram file download timed out.")) from None
        except httpx.TimeoutException:
            raise self._failed(RuntimeError("Telegram file download timed out.")) from None
        except httpx.HTTPError as exc:
            raise self._failed(RuntimeError(
                f"Telegram file download transport failed ({type(exc).__name__})."
            )) from None
        except TelegramBindingChanged:
            raise  # no fallback to the local store either: the operation ends here
        except RuntimeError as exc:
            failure = self._failed(exc)
            if failure is not exc:
                raise failure from None  # nor after a replaced token's late failure
            if not self.files_dir:
                raise
            # Off the shared event loop: the store may be a slow or network disk.
            content = await asyncio.to_thread(self._read_file_from_disk, file_path, exc, limit)
        return bytes(content)

    def _read_file_from_disk(self, file_path: str, cause: Exception, limit: Optional[int] = None) -> bytes:
        """Read a file of a --local server from its store (tdlib/telegram-bot-api#26), at most ``limit`` bytes
        (the owner's own files: this bridge's cap; a group's for the relay: the connector's).

        Absolute paths are taken as the server names them, others are joined under the
        store. Lexical confinement runs first, a pure comparison, so a UNC path is refused
        before resolve() could touch an unrelated share; either spelling of the store passes
        (it may be a symlinked one, as /tmp on macOS). The resolved path must stay inside the
        resolved store and is the one opened, without following a final symlink; the type
        comes from the open file, and at most the cap plus one byte is read.
        """
        configured = pathlib.Path(self.files_dir)
        store = configured.resolve()
        raw = pathlib.Path(str(file_path or ""))
        candidate = raw if raw.is_absolute() else store / raw
        if not (candidate.is_relative_to(configured) or candidate.is_relative_to(store)):
            raise cause from None
        resolved = candidate.resolve()
        if not resolved.is_relative_to(store):
            raise cause from None
        limit = _MAX_TELEGRAM_DOWNLOAD_BYTES if limit is None else int(limit)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        try:
            handle = os.fdopen(os.open(resolved, flags), "rb")
        except OSError:
            raise cause from None
        with handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise cause from None
            data = handle.read(limit + 1)
        if len(data) > limit:
            raise TelegramDownloadTooLarge(_too_large(limit)) from cause
        return data

    async def get_updates(self, offset: int, allowed_updates: Optional[list[str]] = None, *,
                          poll_timeout: int = 20) -> list[dict]:
        """``allowed_updates`` replaces Telegram's remembered selection (only while groups are on,
        lib/telegram_group_feed.py); None leaves it as it is."""
        data: dict[str, Any] = {"timeout": poll_timeout, "offset": offset}
        if allowed_updates is not None:
            data["allowed_updates"] = json.dumps(list(allowed_updates))
        payload = await self.call("getUpdates", data=data, timeout=25)
        return list(payload.get("result") or [])

    async def send_message(self, chat_id: int, text: str, parse_mode: str = "HTML", *,
                           disable_notification: bool = False) -> int:
        """Send a text message, chunking past Telegram's 4096-unit limit.

        Markdown is converted at block granularity before chunks are packed.
        Protected blocks stay whole unless one block exceeds Telegram's limit;
        oversized blocks are split with active HTML tags re-balanced.
        Returns the LAST chunk's message_id (0 on parse failure / empty input).
        The optional on_message observer receives every confirmed chunk id.
        ``disable_notification`` asks Telegram to deliver every part without sound:
        the owner still gets a notification, a silent one.
        """
        muted = {"disable_notification": True} if disable_notification else {}
        last_message_id = 0
        for formatted in message_chunks(text, parse_mode, limit=self.text_limit):
            last_message_id = await self._send_part(chat_id, formatted, parse_mode, muted)
        return last_message_id

    async def _send_part(self, chat_id: int, formatted: str, parse_mode: str, muted: Dict[str, Any]) -> int:
        """One ordinary message, as plain text once Telegram has refused its HTML; its id, 0 when unknown."""
        data = {"chat_id": str(chat_id), "text": formatted, **muted}
        if parse_mode:
            data["parse_mode"] = parse_mode
        try:
            payload = await self.call("sendMessage", data=data, timeout=20)
        except TelegramRequestRejected as exc:
            if parse_mode != "HTML" or not exc.plain_retry_safe:
                raise
            with replacing_request():
                payload = await self.call(
                    "sendMessage",
                    data={"chat_id": str(chat_id), "text": _telegram_html_to_plain(formatted), **muted},
                    timeout=20,
                )
        return _sent_id(payload)

    async def send_rich_parts(self, chat_id: int, parts: list[tuple[str, Optional[list[str]]]], *,
                              disable_notification: bool = False) -> int:
        """Send an answer whose tables go as Telegram's own (``telegram_rich.rich_message_parts``); its last message's
        id, as ``send_message``. A rich part Telegram refuses as such goes as its ordinary messages. Every request here,
        rich, ordinary or plain, is read strictly: a part of unknown fate is never sent in another form, and in an
        outbound operation the next part follows."""
        muted = {"disable_notification": True} if disable_notification else {}
        last_message_id = 0
        previous, self.native_tables = self.native_tables, True
        try:
            for message, ordinary in parts:
                if ordinary is None:
                    last_message_id = await self._send_part(chat_id, message, "HTML", muted)
                    continue
                data = {"chat_id": str(chat_id), "rich_message": json.dumps({"html": message}, ensure_ascii=False),
                        **muted}
                try:
                    last_message_id = _sent_id(await self.call("sendRichMessage", data=data, timeout=20))
                except TelegramRequestRejected as exc:
                    if not exc.plain_retry_safe:
                        raise
                    with replacing_request():
                        for chunk in ordinary:
                            last_message_id = await self._send_part(chat_id, chunk, "HTML", muted)
        finally:
            self.native_tables = previous
        return last_message_id

    async def edit_message_text(self, chat_id: int, message_id: int, text: str, parse_mode: str = "HTML") -> bool:
        """Replace the text of an existing message in-place (silent mode). Returns True on success.

        Failures (message too old, deleted, identical content, parse error) are
        suppressed so the caller can fall back to send_message + reset tracking.
        """
        formatted = markdown_to_telegram_html(text) if parse_mode == "HTML" else text
        data = {
            "chat_id": str(chat_id),
            "message_id": str(message_id),
            "text": formatted,
        }
        if parse_mode:
            data["parse_mode"] = parse_mode
        try:
            await self.call("editMessageText", data=data, timeout=20)
            return True
        except TelegramBindingChanged:
            raise  # never a failed edit to fall back from: nothing more goes out through this token
        except Exception as exc:
            # "message is not modified" means the bubble already shows this exact
            # text — treat it as success so the caller does NOT post a duplicate.
            if "not modified" in str(exc).lower():
                return True
            return False

    async def send_chat_action(self, chat_id: int, action: str = "typing") -> None:
        await self.call("sendChatAction", data={"chat_id": str(chat_id), "action": action}, timeout=10)

    async def send_photo(self, chat_id: int, image_base64: str, *, caption: str = "", mime: str = "image/png", parse_mode: str = "HTML") -> None:
        filename = "image.png" if mime == "image/png" else "image.jpg"
        files = {"photo": (filename, base64.b64decode(image_base64), mime)}
        formatted = markdown_to_telegram_html(caption) if parse_mode == "HTML" else caption
        data = {"chat_id": str(chat_id), "caption": formatted}
        if parse_mode:
            data["parse_mode"] = parse_mode
        await self.call("sendPhoto", data=data, files=files, timeout=30)

    async def send_document(
        self, chat_id: int, file_bytes: bytes | BinaryIO, filename: str = "file", *, caption: str = "", parse_mode: str = "HTML"
    ) -> None:
        """Send bytes or a borrowed binary file through the existing multipart call."""
        safe_name = (str(filename or "file").replace("\r", " ").replace("\n", " ").strip() or "file")
        files = {"document": (safe_name, file_bytes, "application/octet-stream")}
        formatted = markdown_to_telegram_html(caption) if (caption and parse_mode == "HTML") else caption
        data = {"chat_id": str(chat_id)}
        if formatted:
            data["caption"] = formatted
        if parse_mode and (formatted or self.origin_label):  # a label alone is still HTML
            data["parse_mode"] = parse_mode
        await self.call("sendDocument", data=data, files=files, timeout=60)

    async def send_audio(
        self,
        chat_id: int,
        file_bytes: bytes | BinaryIO,
        filename: str,
        *,
        caption: str = "",
        mime: str = "audio/mpeg",
        parse_mode: str = "HTML",
    ) -> None:
        """Send MP3/M4A bytes through Telegram's native audio player."""
        safe_name = (str(filename or "audio").replace("\r", " ").replace("\n", " ").strip() or "audio")
        files = {"audio": (safe_name, file_bytes, str(mime or "audio/mpeg"))}
        formatted = markdown_to_telegram_html(caption) if (caption and parse_mode == "HTML") else caption
        data = {"chat_id": str(chat_id)}
        if formatted:
            data["caption"] = formatted
        if parse_mode and (formatted or self.origin_label):  # a label alone is still HTML
            data["parse_mode"] = parse_mode
        await self.call("sendAudio", data=data, files=files, timeout=60)

    async def send_message_with_inline_keyboard(
        self, chat_id: int, text: str, keyboard: list[list[dict]], parse_mode: str = "HTML"
    ) -> int:
        """Send a message with an inline keyboard (list of button rows); return its message id (0 if unknown)."""
        import json as _json
        reply_markup = _json.dumps({"inline_keyboard": keyboard})
        formatted = markdown_to_telegram_html(text) if parse_mode == "HTML" else text
        data = {"chat_id": str(chat_id), "text": formatted, "reply_markup": reply_markup}
        if parse_mode:
            data["parse_mode"] = parse_mode
        payload = await self.call(
            "sendMessage",
            data=data,
            timeout=20,
        )
        try:
            return int(((payload or {}).get("result") or {}).get("message_id") or 0)
        except (AttributeError, TypeError, ValueError):
            return 0

    async def answer_callback_query(self, callback_query_id: str, *, text: str = "") -> None:
        """Acknowledge a callback query from an inline button press. One Telegram holds too old for it (a press asked
        again after a wait) costs its toast only, never what follows the press."""
        data: dict = {"callback_query_id": callback_query_id}
        if text:
            data["text"] = _clip_u16(text, 200)
        try:
            await self.call("answerCallbackQuery", data=data, timeout=10)
        except TelegramRequestRejected as exc:
            if exc.status_code != 400:
                raise

    async def download_photo(self, file_id: str) -> tuple[str, str]:
        file_path, content = await self._get_file_bytes(file_id)
        mime = mimetypes.guess_type(file_path)[0] or "image/jpeg"
        return base64.b64encode(content).decode("ascii"), mime

    async def download_file(self, file_id: str) -> bytes:
        """Download an arbitrary file from Telegram servers and return its raw bytes."""
        _, content = await self._get_file_bytes(file_id)
        return content

    async def _get_file_bytes(self, file_id: str) -> tuple[str, bytes]:
        payload = await self.call("getFile", data={"file_id": file_id}, timeout=20)
        result = payload.get("result") or {}
        file_path = str(result.get("file_path") or "").strip()
        if not file_path:
            raise RuntimeError("Telegram file path is missing")
        size = result.get("file_size")
        known_size = type(size) is int and size >= 0
        if known_size and size > _MAX_TELEGRAM_DOWNLOAD_BYTES:
            raise TelegramDownloadTooLarge("Telegram file exceeds the 10 MiB download limit.")
        content = await self._download_bytes(file_path)
        if known_size and len(content) != size:
            raise RuntimeError("Telegram file download length does not match getFile.")
        return file_path, content

    async def edit_message_text_with_inline_keyboard(
        self, chat_id: int, message_id: int, text: str, keyboard: list[list[dict]], parse_mode: str = "HTML"
    ) -> bool:
        """Edit a message and keyboard in-place; return whether it is current."""
        import json as _json
        reply_markup = _json.dumps({"inline_keyboard": keyboard})
        formatted = markdown_to_telegram_html(text) if parse_mode == "HTML" else text
        data = {
            "chat_id": str(chat_id),
            "message_id": str(message_id),
            "text": formatted,
            "reply_markup": reply_markup,
        }
        if parse_mode:
            data["parse_mode"] = parse_mode
        try:
            await self.call("editMessageText", data=data, timeout=20)
            return True
        except TelegramBindingChanged:
            raise
        except Exception as exc:
            return str(exc) == "Telegram API editMessageText: message is not modified."


async def edit_panel(api, client, chat_id: int, message_id: int, text: str, keyboard: list[list[dict]],
                     **format_options) -> int:
    """Return the message that carries this panel, or 0 when a fresh send's id is unknown."""
    if await client.edit_message_text_with_inline_keyboard(chat_id, message_id, text, keyboard, **format_options):
        return message_id
    api.log("warning", "Telegram panel edit failed; sending a fresh panel.")
    return await client.send_message_with_inline_keyboard(chat_id, text, keyboard, **format_options)


_MENU_TEXTS_EN = {
    "menu_title_strict": "🤖 **Ouroboros Control Panel**\nStrict mode is active. Owner /panic remains available.\n\nSelect action:",
    "menu_title": "🤖 **Ouroboros Control Centre**\nCommand Mode: `{command_mode}`\nLanguage: `{language}`\n\nExplore and monitor the core using the buttons below:",
    "btn_metrics": "📉 Status & Metrics",
    "btn_mind": "🧠 Consciousness",
    "btn_tasks": "📋 Tasks",
    "btn_language": "🌐 Interface language",
    "btn_refresh": "🔄 Update parameter card",
    "btn_back": "⬅️ Back to main panel",
    "btn_stop_bg": "Turn off consciousness",
    "btn_start_bg": "Turn on consciousness",
    "metrics_title": "📊 **Ouroboros live metrics**\n\n{info_text}\n---",
    "mind_title": "🧠 **Background Consciousness**\n\nCurrent state: {state_str}\n\nBackground thinking processes information between your chat queries.",
    "mind_panel_title": "🧠 Consciousness",
    "mind_preview_in_app": "The full preview does not fit in Telegram. To continue, open Dashboard › Consciousness in the Ouroboros app.",
    "mind_gloss": "When Ouroboros acts",
    "mind_state_unknown": "The current position could not be read.",
    "mind_switch_on_title": "Turn on consciousness?",
    "mind_switch_off_title": "Turn off consciousness?",
    "mind_switch_unread": "What it would change could not be read.",
    "mind_preview_door": "To see what changes before deciding, open Dashboard › Consciousness in the Ouroboros app.",
    "mind_switch_kept": "Left as it is.",
    "mind_switch_expired": "This preview is no longer current. Open Consciousness again.",
    "mind_switch_opening": "The panel is still opening. Tap the button again in a moment.",
    "mind_switch_reading": "Reading…",
    "mind_confirm_on": "Turn on",
    "mind_keep_on": "Keep off",
    "mind_confirm_off": "Turn off",
    "mind_keep_off": "Keep on",
    "mind_turn_requested": "Requesting the change…",
    "mind_turn_unconfirmed": "The request was sent. The new position is not confirmed yet.",
    "mind_already_on": "Consciousness is already on",
    "mind_desktop_only": "Panic-stopped tasks stay stopped here. You can resume them individually.",
    "mind_people_week": "People who wrote in the last 7 days:",
    "mind_people_count": "{place}: {n}",
    "mind_people_at_least": "{place}: at least {n}",
    "tasks_title": "📋 Tasks",
    "lang_title": (
        "🌐 **Interface language of this installation**\n"
        "The web UI, the desktop window and this bot follow one choice.\n"
        "Currently active: **{language}**\n\n"
        "For any other language send `/language <name>` — a code such as pt-BR, a language name, "
        "or a description of a language to invent."
    ),
    "lang_english": "🇬🇧 English (source)",
    "lang_changed": "✅ Interface language changed to {language}",
    "lang_failed": "⚠️ The language could not be changed: {reason}",
    "lang_needs_model": "⚠️ A language name needs a model: set one up in Settings → Models, or send a code such as `/language pt-BR`.",
    "help_text": (
        "🤖 **Ouroboros Telegram Help**\n\n"
        "Available commands:\n"
        "• `/menu` — Show interactive control panel with active tabs\n"
        "• `/language` — Change the interface language of this installation\n"
        "• `/status` — Request live system status (if allowed)\n"
        "• `/panic` — Emergency stop for the bound owner, in every mode\n"
        "• `/help` — Show this friendly usage guide\n\n"
        "In Ouroboros, open the Telegram skill's settings to choose a command mode. "
        "`/menu`, `/language`, `/help` and the owner's `/panic` work in every mode.\n"
        "• **strict** — no other commands\n"
        "• **safe_commands** — `/status` and `/bg status` too\n"
        "• **full_access** — also `/bg on`, `/bg off`, `/evolve`, `/review` and `/restart`"
    ),
    "slash_blocked_strict": "⛔ This command is not allowed in strict mode. Use `/menu` to see available options, or change the mode in the Telegram skill's settings.",
    "slash_blocked_mode": "⛔ This command is not allowed in the current mode. Use `/menu` to see available options.",
    "not_authorized": "Not authorized",
    "updating_status": "Updating status metrics...",
    "restricted_safe": "⛔ Restricted in safe mode",
    "unknown_command": "Unknown command",
    "use_miniapp": "Use the Mini App.",
    "update_failed": "Could not confirm that Ouroboros received that Telegram update.",
    "reply_not_linked": "Sent, but not linked to the earlier work: a message from before this bridge update can't be matched safely.",
    "reply_target_unavailable": "Not started: the message or card you replied to is unavailable",
    "metrics_budget_status": "• **Budget Status:**\n  Spent: `${spent_usd}`\n  Limit: `${total_budget}`\n  Remaining: `${rem}`\n\n• **System Environment:**\n  Branch: `{branch}`\n  BG Thoughts: `{bg_status}`",
    "file_too_large_notice": "{filename} is saved in Ouroboros. This file exceeds the Telegram upload limit and cannot be mirrored here.",
    "file_open_app_hint": "Open the app to download it.",
    "attachments_not_attached": "Not attached to the task: {names}",
    "routing_choose_target": "Choose a target for the last message:",
    "routing_more_targets": "…and {count} more in the web chat.",
    "routing_reply_with_number": "Reply with a number, or tap an option in the web chat.",
    "btn_open_app": "Open Ouroboros",
    "budget_unbounded": "unbounded",
    "bg_active_label": "ACTIVE",
    "bg_sleeping_label": "SLEEPING",
    "btn_settings": "⚙️ Settings",
    "settings_title": "⚙️ **Telegram Settings**\nConfigure the Telegram control panel and message display:",
    "btn_silent_on": "🔕 Silent Mode: ON",
    "btn_silent_off": "🔔 Silent Mode: OFF",
    "quiet_toggled_on": "🔕 Silent mode on: replies and progress arrive without sound; questions, files "
                        "and problems keep their sound.",
    "quiet_toggled_off": "🔔 Silent mode off: replies arrive with their usual sound.",
    "cmd_menu": "Interactive panel",
    "cmd_language": "Interface language",
    "cmd_status": "Request status",
    "cmd_help": "Usage guide",
    "cmd_evolve": "Start an evolution campaign",
    "cmd_bg": "Background consciousness on/off",
    "cmd_review": "Run a self-review",
    "cmd_restart": "Restart the agent",
    "cmd_panic": "Emergency stop",
    "panic_earlier": "An earlier Panic did not stop this start; what became of it is unknown. To stop now, send /panic again.",
    "panic_unconfirmed": "Panic was not confirmed and will not be retried. Check Ouroboros on the host computer.",
    "panic_waits": "Not stopped yet: Ouroboros has not taken this Panic. It is asked again every second, and you will see "
                   "here when it has. If you can, stop Ouroboros on its computer.",
    "panic_taken": "Ouroboros has taken this Panic and is stopping.",
    "message_waits": "Ouroboros is not taking messages right now. What you sent waits here and goes in as soon as it can.",
    "before_panic": "What you sent before this Panic may not have been done. If you still want it, send it again.",
    "finish_on_computer": "{label}: finish this on the computer running Ouroboros (Settings › Extensions › {skill}). "
                          "The sign-in returns to that computer, so a phone that cannot reach it cannot finish it.",
    "open_mcp_server": "{label}: on the computer running Ouroboros, open Settings › Extensions › {server}.",
    "connected": "✅ Connected. What you write here goes to Ouroboros; /panic stops it completely.",
    "pairing_waits": "This bot waits for its owner's link from Ouroboros setup. Open that link (scan its QR code) "
                     "and press Start. Without the link, the owner can enter this chat's ID, {chat_id}, in Ouroboros: "
                     "Settings › Extensions › Telegram › Telegram Chat ID.",
}
# Every line the bridge composes is English source here and translated by the install's
# memory under the one interface language (lib/telegram_i18n.py); the skill ships no
# dictionary, the light model fills the memory when a language is chosen.
_LOCALIZED_TEXTS = Index("menu", _MENU_TEXTS_EN, "the Telegram bot's control panel: titles, buttons, notices, command descriptions",
                         asked={"unavailable": "unavailable"})


def panel_text(lang: Optional[str], key: str, **fields: Any) -> str:
    """A panel's words in ``lang``, or the English as written where they would not fit one message: Telegram refuses
    a longer panel whole, its buttons with it."""
    text = _LOCALIZED_TEXTS[lang].format(key, **fields)
    return text if _u16len(text) <= _TELEGRAM_TEXT_LIMIT else _LOCALIZED_TEXTS[None].format(key, **fields)
