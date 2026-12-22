"""Byte-preserving Markdown structure for reference books and knowledge notes.

Parsing describes physical sources only. Callers decide which links are required,
what note metadata means, and whether a selected view is sufficient for a decision.
The existing tree-sitter Markdown grammars own syntax; PyYAML owns frontmatter.
"""

from __future__ import annotations

import bisect
import hashlib
import html
import re
import string
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, Sequence

import yaml


class MarkdownSourceError(ValueError):
    """A source could not be parsed; its original bytes remain authoritative."""


def _markdown_parser(grammar: str, source_path: str) -> Any:
    """Native parsers are mutable, so each source owns its parser instances.

    Keep the optional native dependency off the context import path. Python
    already caches imported grammar bindings; no shared mutable parser is needed.
    """
    try:
        from tree_sitter_language_pack import get_parser

        return get_parser(grammar)
    except Exception as exc:
        raise MarkdownSourceError(
            f"{source_path}: Markdown parser unavailable ({grammar}: {type(exc).__name__}: {exc})"
        ) from exc


@dataclass(frozen=True)
class SourceRange:
    """Physical UTF-8 byte interval [start, end) and inclusive LF line bounds."""

    start_byte: int
    end_byte: int
    start_line: int
    end_line: int


@dataclass(frozen=True)
class MarkdownHeading:
    title: str
    level: int
    span: SourceRange
    section: SourceRange


@dataclass(frozen=True)
class MarkdownLink:
    label: str
    destination: str
    span: SourceRange


@dataclass(frozen=True)
class MarkdownSource:
    source_path: str
    raw: bytes
    sha256: str
    frontmatter: Mapping[str, Any] | None
    frontmatter_span: SourceRange | None
    body_span: SourceRange
    headings: tuple[MarkdownHeading, ...]
    paragraphs: tuple[SourceRange, ...]
    lists: tuple[SourceRange, ...]
    list_items: tuple[SourceRange, ...]
    links: tuple[MarkdownLink, ...]
    code_blocks: tuple[SourceRange, ...]

    @property
    def text(self) -> str:
        return self.raw.decode("utf-8")

    def text_at(self, span: SourceRange) -> str:
        if not 0 <= span.start_byte <= span.end_byte <= len(self.raw):
            raise ValueError("source range is outside the Markdown source")
        return self.raw[span.start_byte:span.end_byte].decode("utf-8")

    def lines(self, start_line: int = 1, max_lines: int | None = None) -> SourceRange:
        """Select physical LF lines, without inventing a composed-book address."""
        newlines = _newlines(self.raw)
        starts = [0] + [at + 1 for at in newlines]
        total = len(starts) - int(bool(self.raw) and self.raw.endswith(b"\n"))
        if isinstance(start_line, bool) or start_line < 1 or start_line > total:
            raise ValueError("start_line is outside the Markdown source")
        if max_lines is not None and (isinstance(max_lines, bool) or max_lines < 1):
            raise ValueError("max_lines must be positive")
        last = total if max_lines is None else min(total, start_line + max_lines - 1)
        end = starts[last] if last < len(starts) else len(self.raw)
        return _range(newlines, starts[start_line - 1], end)


def _newlines(raw: bytes) -> list[int]:
    """The byte offset of every LF, in order: one index per parse, so no range recounts the source from byte 0."""
    offsets, at = [], raw.find(b"\n")
    while at >= 0:
        offsets.append(at)
        at = raw.find(b"\n", at + 1)
    return offsets


def _range(newlines: Sequence[int], start: int, end: int) -> SourceRange:
    """``[start, end)`` and the LF lines of its first and last byte: the LFs before a byte, bisected."""
    first = bisect.bisect_left(newlines, start) + 1
    last = bisect.bisect_left(newlines, max(start, end - 1)) + 1
    return SourceRange(start, end, first, last)


def _frontmatter(raw: bytes) -> tuple[Mapping[str, Any] | None, int]:
    lines = raw.split(b"\n")
    if not lines or lines[0].rstrip(b"\r") != b"---":
        return None, 0
    offset = len(lines[0]) + 1
    for line in lines[1:]:
        if line.rstrip(b"\r") in (b"---", b"..."):
            value = yaml.safe_load(raw[len(lines[0]) + 1:offset].decode("utf-8"))
            if value is not None and not isinstance(value, dict):
                raise ValueError("Markdown frontmatter must be a YAML mapping")
            return value or {}, min(len(raw), offset + len(line) + 1)
        offset += len(line) + 1
    # An opening thematic break without a closing delimiter is ordinary Markdown.
    return None, 0


def _markdown_value(value: str) -> str:
    """Decode Markdown destination escapes without normalizing physical paths."""
    out: list[str] = []
    index = 0
    while index < len(value):
        if value[index] == "\\" and index + 1 < len(value) and value[index + 1] in string.punctuation:
            index += 1
        out.append(value[index])
        index += 1
    return html.unescape("".join(out))


def _link_label(value: bytes) -> str:
    """A reference's and its definition's label, as the two are matched."""
    return " ".join(_markdown_value(value.decode("utf-8", "replace").strip("[]")).split()).casefold()


def _nodes(root: Any) -> Iterator[Any]:
    """``root`` and every named node under it, in document order."""
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.named_children))


def _destination(value: str) -> str:
    if value.startswith("<") and value.endswith(">"):
        value = value[1:-1]
    return _markdown_value(value)


# Negative evidence only. A nonempty token separates whitespace runs and cannot
# consume another marker, even on malformed text with overlapping link starts.
_LINK_MARKER = re.compile(rb"\][(:]")
_LINK_TOKEN = rb"[^\x00-\x20\x7f()<>\[\]\\]+"
_SIMPLE_DESTINATION = rb"(<" + _LINK_TOKEN + rb">|" + _LINK_TOKEN + rb")"
_INLINE_LINK_TAIL = re.compile(rb"[ \t]*" + _SIMPLE_DESTINATION + rb"[ \t]*\)")
_REFERENCE_LINK_TAIL = re.compile(rb"[ \t]*" + _SIMPLE_DESTINATION + rb"[ \t]*(?=\r?\n|\Z)")


def may_link_to(raw: bytes, matches: Callable[[str], bool]) -> bool:
    """Only rule out notes whose possible destinations are all ruled out by ``matches``.

    The link nodes we read take their destination after literal `](` or `]:`.
    Both need an earlier label opener (possibly on another line). Check only
    a complete one-token tail; multiline destinations, escapes, titles and
    ambiguous tails go to the grammar. Only the full parser can confirm a link.
    """
    if b"\x00" in raw:  # The parser can consume a NUL between `]` and `(`.
        return True
    opener = raw.find(b"[")
    if opener < 0:
        return False
    for marker in _LINK_MARKER.finditer(raw, opener):
        pattern = _INLINE_LINK_TAIL if marker[0] == b"](" else _REFERENCE_LINK_TAIL
        tail = pattern.match(raw, marker.end())
        if tail is None:
            return True
        try:
            token = tail[1].decode("utf-8")
            if token.startswith(("'", '"')) or (not token.isascii() and token.split(maxsplit=1) != [token]):
                return True  # leave title-like tokens and non-ASCII whitespace to the grammar
            destination = _destination(token)
        except ValueError:  # e.g. an outsize numeric entity in a fenced example
            return True
        if matches(destination):
            return True
    return False


def _heading_title(node: Any) -> str:
    content = node.child_by_field_name("heading_content")
    if content is None:
        content = next((c for c in node.named_children if c.type in ("inline", "paragraph")), None)
    return content.text.decode("utf-8").strip() if content else ""


def parse_markdown_navigation(raw: bytes, source_path: str) -> tuple[Mapping[str, Any], str | None]:
    """Read frontmatter and title without building links or physical ranges.

    The same YAML reader and block grammar own syntax. An authored title needs
    no body parse; otherwise visit only as far as the first real heading. This
    projection is not a complete MarkdownSource or evidence of its links.
    """
    try:
        raw.decode("utf-8")
        metadata, body_start = _frontmatter(raw)
        metadata = metadata or {}
        # Missing native grammars must keep the same visible source gap as a
        # complete read, including for a titled archived note.
        block_parser = _markdown_parser("markdown", source_path)
        _markdown_parser("markdown_inline", source_path)
        title = metadata.get("title")
        if isinstance(title, str) and title.strip():
            return metadata, title
        root = block_parser.parse(raw[body_start:]).root_node

        def first_heading(node: Any) -> str | None:
            if node.type in ("atx_heading", "setext_heading"):
                return _heading_title(node)
            for child in node.named_children:
                title = first_heading(child)
                if title is not None:
                    return title
            return None

        return metadata, first_heading(root)
    except MarkdownSourceError:
        raise
    except (UnicodeError, ValueError, yaml.YAMLError) as exc:
        raise MarkdownSourceError(f"{source_path}: {type(exc).__name__}: {exc}") from exc


def parse_markdown_source(raw: bytes, source_path: str) -> MarkdownSource:
    """Parse supplied bytes, including exact Git/index bytes, without any I/O."""
    try:
        return _parse_markdown_source(raw, source_path)
    except MarkdownSourceError:
        raise
    except (UnicodeError, ValueError, yaml.YAMLError) as exc:
        raise MarkdownSourceError(f"{source_path}: {type(exc).__name__}: {exc}") from exc


def _parse_markdown_source(raw: bytes, source_path: str) -> MarkdownSource:
    raw.decode("utf-8")  # Strict decoding; no replacement bytes or newline rewrite.
    frontmatter, body_start = _frontmatter(raw)
    block_parser = _markdown_parser("markdown", source_path)
    inline_parser = _markdown_parser("markdown_inline", source_path)
    nodes = list(_nodes(block_parser.parse(raw[body_start:]).root_node))
    newlines = _newlines(raw)

    def span(node: Any) -> SourceRange:
        return _range(newlines, body_start + node.start_byte, body_start + node.end_byte)

    definitions: dict[str, str] = {}
    for _, label, target in _link_definitions(nodes):
        definitions.setdefault(label, target)

    headings: list[MarkdownHeading] = []
    links: list[MarkdownLink] = []
    for node in nodes:
        if node.type in ("atx_heading", "setext_heading"):
            marker = next((c.type for c in node.named_children if "marker" in c.type or "underline" in c.type), "")
            level = int(marker[5]) if marker.startswith("atx_h") else (1 if "h1" in marker else 2)
            headings.append(MarkdownHeading(
                _heading_title(node), level,
                span(node), span(node.parent) if node.parent.type == "section" else span(node),
            ))
        if node.type != "inline":
            continue
        base = body_start + node.start_byte

        def inline_links(part: Any) -> None:
            if part.type == "image":
                return
            if part.type in ("inline_link", "full_reference_link", "collapsed_reference_link", "shortcut_link"):
                children = {child.type: child for child in part.named_children}
                text_node = children.get("link_text")
                label_node = children.get("link_label") or text_node
                destination = children.get("link_destination")
                target = (_destination(destination.text.decode("utf-8")) if destination else
                          definitions.get(_link_label(label_node.text), "") if label_node else "")
                if target:
                    links.append(MarkdownLink(
                        text_node.text.decode("utf-8") if text_node else "",
                        target, _range(newlines, base + part.start_byte, base + part.end_byte),
                    ))
                return
            for child in part.named_children:
                inline_links(child)

        inline_links(inline_parser.parse(node.text).root_node)
    return MarkdownSource(
        str(source_path), raw, hashlib.sha256(raw).hexdigest(), frontmatter,
        _range(newlines, 0, body_start) if body_start else None, _range(newlines, body_start, len(raw)),
        tuple(headings), tuple(span(n) for n in nodes if n.type == "paragraph"),
        tuple(span(n) for n in nodes if n.type == "list"),
        tuple(span(n) for n in nodes if n.type == "list_item"), tuple(links),
        tuple(span(n) for n in nodes if n.type == "code_fence_content"),
    )


def _link_definitions(nodes: Iterable[Any]) -> Iterator[tuple[Any, str, str]]:
    for node in nodes:
        if node.type == "link_reference_definition":
            parts = {child.type: child for child in node.named_children}
            if "link_label" in parts and "link_destination" in parts:
                yield node, _link_label(parts["link_label"].text), _destination(parts["link_destination"].text.decode())


def flatten_markdown_links(raw: bytes, matches: Callable[[str], bool]) -> bytes:
    """Keep the labels of selected destinations and remove their reference definitions, in source bytes.

    This is a document rewrite, not a rendering: public links, literal code, layout and line endings stay.
    Look at table cells as well as paragraphs; a definition can be used from either.
    """
    nodes = list(_nodes(_markdown_parser("markdown", "exported Markdown").parse(raw).root_node))
    parser = _markdown_parser("markdown_inline", "exported Markdown")
    definitions: dict[str, str] = {}
    edits: list[tuple[int, int, bytes]] = []
    for definition, label, target in _link_definitions(nodes):
        definitions.setdefault(label, target)
        if matches(target):
            # Keep line boundaries even when the definition owns the terminating newline.
            ending = re.findall(rb"\r?\n", definition.text)
            edits.append((definition.start_byte, definition.end_byte, b"".join(ending)))
    for node in nodes:
        if node.type not in ("inline", "pipe_table_cell"):
            continue
        for link in _inline_parts(node.text, bytearray(node.text), parser, definitions.keys()):
            if link.type not in _LINKS or link.type == "image":
                continue
            parts = {child.type: child for child in link.named_children}
            text = parts.get("link_text")
            if text is None:
                continue
            name = parts.get("link_label") or text
            dest = parts.get("link_destination")
            original = node.text
            target = (_destination(original[dest.start_byte:dest.end_byte].decode()) if dest else
                      definitions.get(_link_label(original[name.start_byte:name.end_byte]), ""))
            if target and matches(target):
                # Drop the delimiters rather than replacing the entire range, retaining nested label markup.
                base = node.start_byte
                lead = base + link.start_byte
                label = original[text.start_byte:text.end_byte]
                prefix = raw[raw.rfind(b"\n", 0, lead) + 1:lead]
                # Exposing a literal label at a block start must not open a fence or alter the following block.
                fence = re.match(rb"^ {0,3}(`{3,}(?!`)[^`\r\n]*|~{3,}(?!~)[^~\r\n]*)$", prefix + label)
                if fence:
                    mark = fence.start(1)
                    edits.append((base + text.start_byte + mark - len(prefix),
                                  base + text.start_byte + mark - len(prefix), b"\\"))
                edits.extend(((lead, base + text.start_byte, b""),
                              (base + text.end_byte, base + link.end_byte, b"")))
    output, at = [], 0
    for start, end, replacement in sorted(edits):
        if start >= at:
            output.extend((raw[at:start], replacement))
            at = end
    return b"".join((*output, raw[at:]))


# What the grammars call a mark: its own characters are not drawn, what it marks is.
_MARK = re.compile("marker|delimiter|underline|continuation|definition|info_string|thematic_break")
_LINKS = ("inline_link", "image", "full_reference_link", "collapsed_reference_link", "shortcut_link")
_FORMULAS = {b"$$": b"$$", b"\\(": b"\\)", b"\\[": b"\\]"}
_ENTITY = re.compile(rb"&#?\w+;")
_PAIRS = ("emphasis", "strong_emphasis", "strikethrough")


def _punctuated(text: bytes) -> bytes:
    """``text`` with each non-ASCII punctuation or symbol character as dots of its own byte length: the card's parser
    reads it as punctuation, so ``«**x**»`` pairs, and every byte offset stays."""
    if text.isascii():
        return text
    chars = text.decode("utf-8", "surrogatepass")
    return b"".join(
        b"." * len(char.encode("utf-8", "surrogatepass")) if ord(char) > 127 and unicodedata.category(char)[0] in "PS"
        else char.encode("utf-8", "surrogatepass") for char in chars)


def _unflanked(pair: Any, text: bytes) -> list[Any]:
    """The marks of an emphasis or strikethrough pair the card draws as written, because its opening or closing run
    could not open or close one: a run of ``*`` needs CommonMark's flanking (Unicode punctuation and symbols count as
    punctuation, so ``*.py, *.js`` and ``a**«b»**c`` stay), ``~`` only a word beside it (``~2 h, risk ~10%``)."""
    marks = [child for child in pair.children if "delimiter" in child.type]
    half = len(marks) // 2
    if not marks or len(marks) % 2:
        return []
    opening, closing = marks[:half], marks[half:]

    def kind(char: str) -> tuple[bool, bool]:  # (is whitespace or an edge, is punctuation)
        return (not char or char.isspace(), bool(char) and unicodedata.category(char)[0] in "PS")

    def drawn(first: Any, last: Any, opens: bool) -> bool:
        # Read one adjacent character (up to four UTF-8 bytes), not the paragraph for every mark.
        start, end = first.start_byte, last.end_byte
        blank_before, punct_before = kind(text[max(0, start - 4):start].decode("utf-8", "ignore")[-1:])
        blank_after, punct_after = kind(text[end:end + 4].decode("utf-8", "ignore")[:1])
        mark = text[first.start_byte:first.start_byte + 1]
        if mark == b"~":
            return not (blank_after if opens else blank_before)
        left = not blank_after and (not punct_after or blank_before or punct_before)
        right = not blank_before and (not punct_before or blank_after or punct_after)
        if mark == b"_":
            left, right = left and (not right or punct_before), right and (not left or punct_after)
        return left if opens else right

    if drawn(opening[0], opening[-1], True) and drawn(closing[0], closing[-1], False):
        return []
    return marks


def markdown_words(text: str) -> str:
    """The words Markdown ``text`` draws: the text itself without the ranges the grammars name as marks. A link or an
    image keeps its label alone (a reference only when the text defines it), an entity reads as its character in prose
    and in a formula, whose TeX otherwise stays as written; code always does. Raises ``MarkdownSourceError`` while the
    grammars cannot be loaded."""
    raw = str(text or "").encode("utf-8", "surrogatepass")
    block, inline = (_markdown_parser(grammar, "markdown words") for grammar in ("markdown", "markdown_inline"))
    nodes = list(_nodes(block.parse(raw).root_node))
    defined = {_link_label(child.text) for node in nodes if node.type == "link_reference_definition"
               for child in node.named_children if child.type == "link_label"}
    cuts = [(node.start_byte, node.end_byte) for node in nodes if _MARK.search(node.type)]
    for node in nodes:
        if node.type in ("inline", "pipe_table_cell"):
            cuts += [(node.start_byte + start, node.start_byte + end, *drawn)
                     for start, end, *drawn in _inline_marks(node.text, inline, defined)]
    words, at = [], 0
    for start, end, *drawn in sorted(cuts):
        if start >= at:  # else inside a range already cut, as an entity of a link's address
            words += [raw[at:start], *drawn]
        at = max(at, end)
    return b"".join([*words, raw[at:]]).decode("utf-8", "surrogatepass")


def _character(entity: bytes) -> bytes:
    return html.unescape(entity.decode("utf-8")).encode("utf-8")


def _undefined_reference(part: Any, text: bytes, defined: Collection[str]) -> bool:
    if part.type not in _LINKS:
        return False
    parts = {child.type: child for child in part.children}
    name = parts.get("link_label") or parts.get("link_text") or parts.get("image_description")
    return "(" not in parts and not (name and _link_label(text[name.start_byte:name.end_byte]) in defined)


def _inline_parts(text: bytes, copy: bytearray, parser: Any, defined: Collection[str]) -> list[Any]:
    """Read past literal brackets in link labels without changing physical byte positions."""
    parts = list(_nodes(parser.parse(bytes(copy)).root_node))
    brackets = [child for part in parts if _undefined_reference(part, text, defined) for child in part.children
                if child.type in ("[", "]", "link_label")]
    if brackets:
        for child in brackets:
            copy[child.start_byte:child.end_byte] = child.text.translate(bytes.maketrans(b"[]", b".."))
        parts = list(_nodes(parser.parse(bytes(copy)).root_node))
    return parts


def _inline_marks(text: bytes, parser: Any, defined: set[str]) -> list[tuple]:
    """The ranges of one paragraph that are not drawn, an entity's with the character drawn instead."""
    # The grammar takes a lone dollar as a formula mark; the card does not.
    copy = bytearray(_punctuated(re.sub(rb"(?<!\$)\$(?!\$)", b".", text)))
    parts = _inline_parts(text, copy, parser, defined)
    unpaired = {mark.start_byte for part in parts if part.type in _PAIRS
                for mark in _unflanked(part, text)}
    cuts, written = [], 0  # up to ``written`` a formula's TeX stands as it is
    for part in parts:
        start, end = part.start_byte, part.end_byte
        if start < written or _undefined_reference(part, text, defined) or start in unpaired:
            continue
        close = _FORMULAS.get(text[start:start + 2]) if part.type in ("latex_block", "backslash_escape") else None
        if close and (at := text.find(close, start + 2)) >= 0:
            cuts += [(start, start + 2), (at, at + 2)]
            cuts += [(*entity.span(), _character(entity[0])) for entity in _ENTITY.finditer(text, start, at)]
            written = at + 2
        elif part.type in ("entity_reference", "numeric_character_reference"):
            cuts.append((start, end, _character(part.text)))
        # A dot substituted for Unicode punctuation is not an escapable ASCII character in the source.
        elif part.type == "hard_line_break" or (part.type == "backslash_escape" and text[start + 1] < 128):
            cuts.append((start, start + 1))
        elif part.type in _LINKS:
            label = next((child for child in part.children if child.type in ("link_text", "image_description")), None)
            cuts += [(start, label.start_byte), (label.end_byte, end)] if label else [(start, end)]
        elif _MARK.search(part.type):
            cuts.append((start, end))
    return cuts
