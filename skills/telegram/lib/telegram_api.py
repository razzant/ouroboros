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
_RICH_TEXT_LIMIT = 32_768  # Unicode characters in Telegram rich text
_AUTHORED_FALLBACK_HTML_MAX_BYTES = 32_768  # bound the expanded ordinary fallback
_RICH_BLOCK_LIMIT = 500
_RICH_TABLE_COLUMNS = 20
_RICH_REJECTION_CODES = {400, 404, 405, 413, 415, 422}
_TABLE_MAX_ROWS = 30
_TABLE_MAX_COLUMNS = 6
_TABLE_MAX_CELL_CHARS = 24
# Match Ouroboros's existing per-photo transfer ceiling for every Telegram download.
_MAX_TELEGRAM_DOWNLOAD_BYTES = 10 * 1024 * 1024
# Outgoing document transport is independent of this integration's inbound cap.
_MAX_TELEGRAM_UPLOAD_BYTES = 50 * 1024 * 1024
_NOT_MODIFIED_PREFIX = "bad request: message is not modified"
# A failure before any request byte could reach Telegram: connecting, a proxy's refused tunnel, a pool wait.
_UNSENT_FAILURES = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError)


def _too_large(limit: int) -> str:
    """This bridge's own cap keeps its words; another limit (the group relay's) names its size."""
    if limit == _MAX_TELEGRAM_DOWNLOAD_BYTES:
        return "Telegram file exceeds the 10 MiB download limit."
    return f"Telegram file exceeds the {max(1, limit // (1024 * 1024))} MiB download limit."

# The requests that create or change a message in the owner's chat. Inside an outbound operation
# (lib/telegram_outbox.py, which sets OUTBOUND_JOURNAL around one mirrored event) each is one journaled part.
JOURNALED_METHODS = frozenset({
    "sendMessage", "sendRichMessage", "sendPhoto", "sendVideo", "sendDocument", "sendAudio", "editMessageText",
})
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
        rich_fallback_safe: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code or 0)
        self.plain_retry_safe = bool(plain_retry_safe)
        self.retry_after = max(0, int(retry_after or 0))
        self.missing_reply = bool(missing_reply)
        self.rich_fallback_safe = bool(rich_fallback_safe)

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


def markdown_to_telegram_html(text: str, *, convert_tables: bool = True) -> str:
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

    # Saved chat links are app-local; keep their labels before rendering tables.
    text = row_link_words(text)
    if convert_tables:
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


_FENCE_OPEN = re.compile(r"^ {0,3}(?:(`{3,})(?!`)[^`]*$|(~{3,}))")
_TABLE_ROW_BREAK = re.compile(r"^ {0,3}(?:>|#{1,6}(?:\s|$)|(?:[-+*]|\d{1,9}[.)])\s)")
_MARKDOWN_PUNCTUATION = re.compile(r"([!-/:-@\[-`{-~])")


def _fence_close(marker: str) -> re.Pattern:
    return re.compile(r"^ {0,3}" + marker[0] + "{" + str(len(marker)) + r",}[ \t]*$")


def _markdown_blocks(text: str, *, authored: bool = False) -> list[str]:
    """Split markdown without bisecting fenced, table, or quote blocks."""
    lines = text.splitlines(keepends=True)
    blocks: list[str] = []
    index = 0

    def body(at: int) -> str:
        return lines[at].rstrip("\r\n")

    def fence(line: str):
        return _FENCE_OPEN.match(line) if authored else re.match(r"^\s*```", line)

    def starts_table(at: int) -> bool:
        return (at + 1 < len(lines) and _is_table_start(body(at), body(at + 1))
                and not (authored and _TABLE_ROW_BREAK.match(body(at))))

    def starts_special(at: int) -> bool:
        return bool(fence(body(at)) or re.match(r"^\s*>", body(at)) or starts_table(at))

    while index < len(lines):
        start = index
        opening = fence(body(index))
        if opening:
            close = _fence_close(opening[1] or opening[2]) if authored else re.compile(r"^\s*```\s*$")
            index += 1
            while index < len(lines):
                closing = close.match(body(index))
                index += 1
                if closing:
                    break
        elif starts_table(index):
            index += 2
            while index < len(lines) and body(index).strip() and "|" in body(index):
                if authored and (fence(body(index)) or _TABLE_ROW_BREAK.match(body(index))):
                    break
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


def _authored_table(block: str) -> list[str]:
    lines = block.splitlines()
    if (len(lines) >= 2 and not (_FENCE_OPEN.match(lines[0]) or _TABLE_ROW_BREAK.match(lines[0]))
            and _is_table_start(*lines[:2])):
        return lines
    return []


def needs_rich_message(text: str) -> bool:
    """An authored table or a reply longer than sendMessage's text limit."""
    return _u16len(text) > _TELEGRAM_TEXT_LIMIT or any(
        _authored_table(block) for block in _markdown_blocks(text, authored=True)
    )


def _rich_markdown_fits(text: str, blocks: list[str], character_count: int) -> bool:
    # Raw HTML (including buttons) and image Markdown may activate media or controls.
    if (character_count > _RICH_TEXT_LIMIT or "<" in text or "![" in text or "\x00" in text
            or _ROW_TARGET.search(text)):
        return False
    if sum(bool(line.strip()) for line in text.splitlines()) > _RICH_BLOCK_LIMIT:
        return False
    for block in blocks:
        table = _authored_table(block)
        if table:
            columns = len(_split_table_row(table[0]))
            # GFM drops surplus cells. Use the wrapping fallback to show them.
            if columns > _RICH_TABLE_COLUMNS or any(len(_split_table_row(row)) > columns for row in table[2:]):
                return False
    return True


def _authored_html_blocks(block: str) -> Iterable[str]:
    table = _authored_table(block)
    if table:
        headings = _split_table_row(table[0])
        if len(table) == 2:
            yield _escape_html(row_link_words(block))
            return
        ending = block[len(block.rstrip("\r\n")):]
        for index, row in enumerate(table[2:], start=2):
            cells = _split_table_row(row)
            fields = [
                f"{(headings[index] if index < len(headings) else '') or f'[{index + 1}]'}: "
                f"{cells[index] if index < len(cells) else ''}"
                for index in range(max(len(headings), len(cells)))
            ]
            separator = ending if index == len(table) - 1 else "\n\n"
            yield markdown_to_telegram_html("\n".join(fields), convert_tables=False) + separator
        return
    lines = block.splitlines(keepends=True)
    opening = _FENCE_OPEN.match(lines[0].rstrip("\r\n")) if lines else None
    if opening:
        close = len(lines) > 1 and _fence_close(opening[1] or opening[2]).match(lines[-1].rstrip("\r\n"))
        code = "".join(lines[1:-1] if close else lines[1:])
        ending = lines[-1][len(lines[-1].rstrip("\r\n")):] if close else ""
        yield f"<pre>{_escape_html(code)}</pre>{ending}"
        return
    yield markdown_to_telegram_html(block, convert_tables=False)


def _authored_fallback_parts(blocks: list[str], limit: int) -> list[str]:
    """Pack every visible part, or signal an exact attachment if padding cannot be sent."""
    rendered = []
    size = 0
    for block in blocks:
        for html in _authored_html_blocks(block):
            size += len(html.encode("utf-8"))
            if size > _AUTHORED_FALLBACK_HTML_MAX_BYTES:
                return []
            rendered.append(html)
    parts = _split_html_balanced("".join(rendered), limit)
    return parts if all(_telegram_html_to_plain(part).strip() for part in parts) else []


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
    chunks: list[str] = []
    buffer = ""

    def append_visible(chunk: str) -> None:
        if _telegram_html_to_plain(chunk).strip():
            chunks.append(chunk)

    for block in _markdown_blocks(text):
        converted = markdown_to_telegram_html(block)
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


def _confirmed_message_id(result: Any) -> int:
    message_id = result.get("message_id") if isinstance(result, dict) else None
    return message_id if type(message_id) is int and message_id > 0 else 0


def _authored_message_id(payload: dict) -> int:
    message_id = _confirmed_message_id(payload.get("result"))
    if not message_id:
        # The outbox returns an id-less answer for a part whose delivery is unknown.
        raise TelegramTransportError("Telegram did not confirm delivery of this reply part.")
    return message_id


class TelegramClient:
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
        """Reserve the origin in Telegram's 1024-unit caption; spill full text once before a format fallback."""
        if self.origin_label and _u16len(self.origin_prefix("HTML") + markdown_to_telegram_html(caption)) > 1024:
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
        if method_text == "sendRichMessage":
            if self.origin_label:
                data = dict(data or {})
                rich = json.loads(data["rich_message"])
                label = _MARKDOWN_PUNCTUATION.sub(r"\\\1", self.origin_label)
                rich["markdown"] = f"*{label}*\n\n{rich['markdown']}"
                data["rich_message"] = json.dumps(rich, ensure_ascii=False)
            if self.reply_to_message_id:
                data = {**(data or {}), "reply_parameters": json.dumps({
                    "message_id": self.reply_to_message_id,
                    "allow_sending_without_reply": not self.strict_reply,
                })}
        elif self.reply_to_message_id and method_text in {"sendMessage", "sendPhoto", "sendVideo", "sendDocument", "sendAudio"}:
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
        rich_fallback_safe = False
        if safe_method == "sendRichMessage":
            explicit_refusal = (payload.get("ok") is False and 400 <= api_status < 500
                                and (response.is_success or response.status_code == api_status))
            server_error = response.status_code >= 500 or (
                response.is_success and payload.get("ok") is False and api_status >= 500
            )
            if not (explicit_refusal or server_error or (response.is_success and payload.get("ok") is True)):
                raise self._failed(TelegramTransportError("Telegram did not confirm the rich message outcome."))
            rich_fallback_safe = explicit_refusal and not missing_reply and api_status in _RICH_REJECTION_CODES
        if safe_method == "editMessageText" and description.casefold().startswith(_NOT_MODIFIED_PREFIX):
            self._observe_message(data, data)
            # Preserve the one benign signal callers rely on without forwarding
            # Telegram's free-form suffix (which may echo the token-bearing URL).
            raise TelegramRequestRejected(
                "Telegram API editMessageText: message is not modified.",
                status_code=response.status_code,
            )
        # Only an explicit refusal permits changing the format and sending this part again.
        plain_retry_safe = (safe_method == "sendMessage" and payload.get("ok") is False
                            and api_status == 400 and not missing_reply)
        if response.status_code >= 400:
            raise self._failed(TelegramRequestRejected(
                f"Telegram API {safe_method} returned HTTP {response.status_code}.",
                status_code=response.status_code,
                plain_retry_safe=plain_retry_safe and response.status_code == 400,
                retry_after=_retry_after(payload), missing_reply=missing_reply,
                rich_fallback_safe=rich_fallback_safe,
            ))
        if not payload.get("ok"):
            raise self._failed(TelegramRequestRejected(
                f"Telegram API rejected {safe_method}.",
                status_code=api_status,
                plain_retry_safe=plain_retry_safe,
                retry_after=_retry_after(payload), missing_reply=missing_reply,
                rich_fallback_safe=rich_fallback_safe,
            ))
        result = payload.get("result")
        if safe_method in {"sendRichMessage", "sendMessage", "sendDocument"} and not _confirmed_message_id(result):
            raise self._failed(TelegramTransportError(f"Telegram did not confirm a message ID during {safe_method}."))
        self.accepted += 1
        self._observe_message(data, result)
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
                                                      unsent=isinstance(exc, _UNSENT_FAILURES),
                                                      cause=type(exc).__name__)) from None
        except httpx.HTTPError as exc:
            raise self._failed(TelegramTransportError(
                f"Telegram API transport failed during {safe_method} ({type(exc).__name__}).",
                unsent=isinstance(exc, _UNSENT_FAILURES), cause=type(exc).__name__,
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

    async def send_authored_message(self, chat_id: int, text: str, *, disable_notification: bool = False) -> int:
        """Deliver an authored private Markdown reply, with a fallback after a definite refusal."""
        source = text.encode("utf-8")
        options = {"disable_notification": True} if disable_notification else {}
        data = {"chat_id": str(chat_id), **options}
        label_chars = len(_MARKDOWN_PUNCTUATION.sub(r"\\\1", self.origin_label)) + 4 if self.origin_label else 0
        character_count = len(text) + label_chars
        blocks = _markdown_blocks(text, authored=True) if len(text) <= _RICH_TEXT_LIMIT else []
        if blocks and _rich_markdown_fits(text, blocks, character_count):
            try:
                payload = await self.call("sendRichMessage", data={
                    **data, "rich_message": json.dumps({"markdown": text}, ensure_ascii=False),
                }, timeout=20)
            except TelegramRequestRejected as exc:
                if not exc.rich_fallback_safe:
                    raise
                with replacing_request():
                    return await self._send_authored_fallback(data, blocks, source)
            return _authored_message_id(payload)
        return await self._send_authored_fallback(data, blocks, source)

    async def _send_authored_fallback(self, data: dict, blocks: list[str], source: bytes) -> int:
        parts = _authored_fallback_parts(blocks, self.text_limit) if b"\x00" not in source else []
        if not parts:
            from ouroboros.markdown_source import flatten_markdown_links

            markdown = flatten_markdown_links(source, lambda target: re.fullmatch(_ROW, target) is not None)
            caption = "Complete reply (original Markdown)." if markdown == source else "Complete reply (Markdown)."
            payload = await self.call("sendDocument", data={**data, "caption": caption},
                                      files={"document": ("reply.md", markdown, "text/markdown")}, timeout=60)
            return _authored_message_id(payload)
        data = {**data, "link_preview_options": json.dumps({"is_disabled": True})}
        return await self._send_message_parts(data, parts, "HTML", require_message_id=True)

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
        parts = message_chunks(text, parse_mode, limit=self.text_limit)
        return await self._send_message_parts({"chat_id": str(chat_id), **muted}, parts, parse_mode)

    async def _send_message_parts(self, options: dict, parts: list[str], parse_mode: str, *,
                                  require_message_id: bool = False) -> int:
        last_message_id = 0
        for formatted in parts:
            data = {**options, "text": formatted}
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
                        data={**options, "text": _telegram_html_to_plain(formatted)},
                        timeout=20,
                    )
            if require_message_id:
                last_message_id = _authored_message_id(payload)
                continue
            try:
                last_message_id = int((payload.get("result") or {}).get("message_id") or 0)
            except (TypeError, ValueError):
                last_message_id = 0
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
        """Acknowledge a callback query from an inline button press."""
        data: dict = {"callback_query_id": callback_query_id}
        if text:
            data["text"] = text
        await self.call("answerCallbackQuery", data=data, timeout=10)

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
        "In Ouroboros, open the Telegram skill's settings to choose a command mode.\n"
        "• **strict** — allow only `/menu`, `/help`, `/language` and owner `/panic`\n"
        "• **safe_commands** — allow status monitoring\n"
        "• **full_access** — allow status + background loop start/stop"
    ),
    "slash_blocked_strict": "⛔ Slash commands are not allowed in strict mode. Use `/menu` to see available options, or change the mode in the Telegram skill's settings.",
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
    "panic_earlier": "An earlier Panic message was not executed again. Its previous outcome is unknown.",
    "panic_unconfirmed": "Panic was not confirmed and will not be retried. Check Ouroboros on the host computer.",
    "finish_on_computer": "{label}: finish this on the computer running Ouroboros (Extensions › Skills › {skill}). "
                          "The sign-in returns to that computer, so a phone that cannot reach it cannot finish it.",
    "connected": "✅ Connected. What you write here goes to Ouroboros; /panic stops it completely.",
    "pairing_waits": "This bot waits for its owner's link from Ouroboros setup. Open that link (scan its QR code) "
                     "and press Start. Without the link, the owner can enter this chat's ID, {chat_id}, in Ouroboros: "
                     "Extensions › Telegram › Telegram Chat ID.",
}
# Every line the bridge composes is English source here and translated by the install's
# memory under the one interface language (lib/telegram_i18n.py); the skill ships no
# dictionary, the light model fills the memory when a language is chosen.
_LOCALIZED_TEXTS = Index("menu", _MENU_TEXTS_EN, "the Telegram bot's control panel: titles, buttons, notices, command descriptions",
                         asked={"unavailable": "unavailable"})
