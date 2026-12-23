"""An answer's tables as Telegram's own: its Rich HTML, and the ordinary messages that say the same.

Only an answer that holds a table is read here (``rich_message_parts``), as the app reads it: code and formulas stay as
written, a reference finds its definition, a table ends where another block starts. Whatever else the bridge sends keeps
``telegram_api``'s conversion, which this module uses and never changes. Pure text: ``TelegramClient.send_rich_parts``
sends the result.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from itertools import accumulate, count, groupby, islice
from typing import Any, Callable, Iterable, Iterator, NamedTuple, Optional

from .telegram_api import (
    _ROW,
    _TABLE_MAX_CELL_CHARS,
    _TABLE_MAX_COLUMNS,
    _TABLE_MAX_ROWS,
    _TELEGRAM_TEXT_LIMIT,
    _escape_html,
    _pack_html,
    _split_table_row,
    _table_html,
    _telegram_html_to_plain,
    _u16len,
)

# What one rich message holds: characters of text, blocks (each table row is one) and a table's columns.
_RICH_TEXT_LIMIT, _RICH_BLOCK_LIMIT, _RICH_TABLE_COLUMNS = 32_768, 500, 20

# Block structure, as GFM has it. A fence's opening run and the words after it (no backtick after backticks); a list
# item's mark, up to its text; a quote's marks; a line that parts an answer (a heading, a rule); any line that is a
# block alone (those and a heading's underline), after which a paragraph may start; a table's second line.
_FENCE = re.compile(r" {0,3}(`{3,}(?!.*`)|~{3,})(.*)")
_LIST_MARK = re.compile(r" {0,3}(?:[-+*]|\d{1,9}[.)])(?: {1,4}(?! )| (?= {4})|$)")
_QUOTE = re.compile(r"(?: {0,3}> ?)+")
_SECTION = re.compile(r" {0,3}(?:#{1,6}(?:\s|$)|(?:={3,}|([-*_])(?:[ \t]*\1){2,})\s*$)")
_ALONE = re.compile(rf"{_SECTION.pattern}| {{0,3}}(?:=+|-+)\s*$")
_DELIMITER = re.compile(r" {0,3}(?=.*[|:])(?:\|[ \t]*)?:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?\s*")
# What ends a paragraph, and a table too, without a blank line. Of numbers only a list's first does: `2. Ann | 97` is a
# row. Indented code ends a table alone.
_BREAK = re.compile(rf"{_ALONE.pattern}| {{0,3}}(?:>|(?:[-+*]|1[.)])[ \t]|`{{3,}}(?!.*`)|~{{3,}})")
_NO_ROW = re.compile(rf"{_BREAK.pattern}| {{0,3}}\t| {{4}}")
# `[label]: address "title"`: the address may stand on the next line, the title may wrap within its paragraph. The
# address opens in Telegram, or is a saved row's.
_WRAP = r"\\.|\\?\n(?![ \t]*(?:\n|\Z))"
_TITLE = rf"""(?:"(?:{_WRAP}|[^"\\\n])*"|'(?:{_WRAP}|[^'\\\n])*'|\((?:{_WRAP}|[^()\\\n])*\))"""
_LABEL = re.compile(r" {0,3}\[(?P<label>(?:\\.|[^\[\]\\\n])+)\]:")
_ADDRESSED = rf"{_LABEL.pattern}[ \t]*\n?[ \t]*(?:<(?P<angled>[^<>\n]+)>|(?P<bare>[^\s<]\S*))"
_TITLED = re.compile(rf"{_ADDRESSED}[ \t]*\n?[ \t]*(?<=\s)(?P<sign>[\"'(])")
_DEFINITION = re.compile(rf"{_ADDRESSED}(?:[ \t]*\n?[ \t]*(?<=\s){_TITLE})?[ \t]*(?:\n|\Z)")
_OPENS = re.compile(rf"(?i:https?|tg|mailto|tel):|{_ROW}\Z")

# What no later step reads: a code span, a formula, an escaped character. Code is found first, as in the app
# (``chat_markdown_source.js``), and formulas in what is left, NULs standing for it: none holds code or ends in it.
_CODE = re.compile(r"(?<!`)(?P<ticks>`+)(?!`)(?P<code>[\s\S]*?)(?<!`)(?P=ticks)(?!`)|\\[^\n]")
_ESCAPED = re.compile(r"\\[^\n\0]")
_FORMULA = re.compile(rf"(?P<math>\$\$[^\0]+?\$\$|\\\([^\0]+?\\\)|\\\[[^\0]+?\\\])|{_ESCAPED.pattern}")
_MARK = re.compile(r"\0(\d+)\0")
_GAP = r"(?:\s|(?<=\n)(?: {0,3}>)+)"  # inside a link: a line of a quote keeps its marks
# A link once those are set aside. Its label's brackets pair one level deep. Its address may stand in angle brackets;
# a bare one's parentheses pair two levels deep, and where they do not, it ends at the first closing one near by.
_LINK = re.compile(
    rf"\[(?P<label>(?:[^\[\]]|\[[^\[\]]*\])*)\](?:\[(?P<name>[^\[\]]*)\]|\({_GAP}*(?:<(?P<angled>[^<>\n]+)>"
    r"|(?P<bare>(?:[^\s()<]|\((?:[^\s()]|\([^\s()]*\))*\))(?:[^\s()]|\((?:[^\s()]|\([^\s()]*\))*\))*"
    rf"|[^\s()<][^\s)]{{0,2000}}))(?:{_GAP}+{_TITLE})?{_GAP}*\))?")
_BARE_URL = re.compile(r"(?i)\bhttps?://[^\s\0*]*[^\s\0*_~.,:;!?'\")\]]")
# A letter or digit of a script that puts spaces between words: all but Thai to Khmer, kana, Han and Hangul.
_SPACED = r"[^\W\u0e00-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003ffff]"
_PAIRED = r"((?:(?!(?<!\w)\*\*(?=[A-Za-z0-9_])|(?<!\S)\*\*(?=\S)).)+?)"  # up to no opener of another bold pair
# What a short row may hold instead of a literal. `$$` twice are prices when a `|` stands between them outside brackets,
# with a space or nothing but `$`, and no sign of TeX does: `| $$ | $$$ |`, not `$$P(A | B)$$`, `$$a|b$$`; `\( | \)` is
# no formula. A backtick is a sign inside a word, or where only a `|` parts it from its pair, which itself opens a
# word's code: `| Ctrl+` | Open | `View` |`.
_PRICES = re.compile(r"\$\$(?=.*\s|[$|]*\Z)(?!.*[\\^_=])(?:[^(\[{|]|\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\}"
                     r"|[(\[{](?!.*[)\]}]))*\|"
                     r"|\\[(\[][ \t]*\|[ \t]*\\[)\]]")
_CELL_DOLLARS = re.compile(r"(?:^|(?<!\\)\|)[ \t]*(\${2,})[ \t]*")
_LOOSE = re.compile(rf"(?<={_SPACED})`|`(?=(?:[ \t]*\|[^`]*|[^`]*\|[ \t]*)`\w[^`|]*(?<!\s)`)")


class _Table(NamedTuple):
    lines: list[str]  # as written: the header, its delimiter, the rows
    rows: list[list[str]]  # their cells, the header's first
    marks: list[str]  # the delimiter's, one for each column of the header
    end: str  # the line end after it


class _Definition(NamedTuple):
    name: str
    address: str  # "" for one Telegram cannot open: it stays as text, and the next line may still be another
    source: str

    @property
    def internal(self) -> bool:
        return self.address.startswith("row:")


class _Unit(NamedTuple):
    """A block before its literals are found, or a line of a paragraph."""
    kind: str
    value: Any
    fresh: bool = True  # it starts a block of its own: no code span reaches into it
    alone: bool = False  # nor a formula, nor does either leave it: a heading, a rule, code, a table
    column: int = 0  # of the text of the list item it stands in
    item: Optional[int] = None  # the indentation of the item it opens

    @property
    def written(self) -> str:
        return self.value.source if self.kind == "definition" else self.value


def _name(label: str) -> str:
    """What a reference and its definition are compared by."""
    return " ".join(label.replace(r"\|", "|").split()).casefold()


def _indent(line: str) -> int:
    wide = line.expandtabs(4)
    return len(wide) - len(wide.lstrip(" "))


def _inside(line: str, column: int) -> str:
    """A line without the first ``column`` columns of its indentation."""
    return " " * (_indent(line) - column) + line.lstrip(" \t") if column else line


def _column(line: str, items: list[int]) -> tuple[int, bool]:
    """The column where a line's own text starts, inside the list items still open on it (``items``, the columns of
    theirs) and those it opens, and whether it opens one."""
    while items and items[-1] > _indent(line):
        items.pop()
    column, listed = items[-1] if items else 0, False
    while mark := _LIST_MARK.match(line, column):
        column, listed = mark.end(), True
        items.append(column)
    return column, listed


def _replaced(source: str, pieces: list[re.Match], by: Callable[[re.Match], str]) -> str:
    """``source`` with each of ``pieces``, in order, as ``by`` gives it."""
    out, at = [], 0
    for piece in pieces:
        out += source[at:piece.start()], by(piece)
        at = piece.end()
    return "".join(out) + source[at:]


def _literals(source: str, ends: Iterable[int] = (), after: Callable[[int], int] = int,
              refused: Callable[[re.Match], Any] = lambda formula: False) -> list[re.Match]:
    """The literals of ``source`` in order. A code span stays between two of ``ends``, its paragraph's; a formula may
    reach over them unless ``refused``. Where one may not start, ``after`` says where to read on."""
    code: list[re.Match] = []
    at = 0
    for end in [*ends, len(source)]:
        while piece := _CODE.search(source, at, end):
            at = after(piece.start())
            if at == piece.start():
                at = piece.end()
                code += [piece] if piece["ticks"] else []
        at = end
    rest, found, at = _replaced(source, code, lambda piece: "\0" * len(piece[0])), [], 0
    while piece := _FORMULA.search(rest, at):
        at = after(piece.start())
        if at > piece.start():
            continue
        if piece["math"] and refused(piece):
            at += 2
            piece = _ESCAPED.match(rest, piece.start())  # `\(` is still an escape, `$$` two signs
        if piece:
            found.append(piece)
            at = piece.end()
    return sorted(code + found, key=re.Match.start)


def _cells(line: str, width: int) -> list[str]:
    """A row's cells. A ``|`` inside code or a formula is the cell's own, however few cells that leaves: a row may omit
    its last ones. Read the dollar marks at cell boundaries before pairing them. Only a row short of the header's
    ``width`` is read again with its doubtful literals as signs, first prices, then backticks too, and only while that
    gives it no more cells than the header has."""
    bare, tiers, openings = set(), {}, set()
    if "$$" in line:
        for mark in _CELL_DOLLARS.finditer(line):
            start, end = mark.span(1)
            if mark.end() == len(line) or line[mark.end()] == "|":
                bare.add(start)
                if end - start > 2:
                    tiers[start] = end
            elif end - start == 2:
                openings.add(start)

    def after(at: int) -> int:
        if doubt > 1 and (sign := _LOOSE.match(line, at)):
            return sign.end()
        return tiers.get(at, at)

    def tight_bars(formula: re.Match) -> bool:
        body = formula[0][2:-2]
        return body.startswith("|") and body.endswith("|") and bool(body.strip(" \t|$"))

    def refused(formula: re.Match) -> bool:
        start, end = formula.span()
        close = end - 2
        if close in tiers:  # three or more dollars alone are a price, at either end
            return True
        if start in bare:
            body = formula[0][2:-2]
            if not body.strip(" \t|") or "$" in _ESCAPED.sub("", body):
                return True  # a cell divider or an unescaped price between bare marks is not display math
            # A saved-row Markdown link between bare marks still belongs to the surrounding table, not to math.
            if "row:" in formula[0] and any(re.fullmatch(_ROW, link["angled"] or link["bare"] or "")
                                             for link in _LINK.finditer(formula[0])):
                return True
            # Keep a complete formula in the following cell, even if its first content is a bar. Do not re-open
            # a tight `$$|x|$$` from its own closing mark to borrow text from the next cell.
            if (close in openings or close in bare and not tight_bars(formula)) and (
                following := _FORMULA.match(formula.string, close)
            ) and following.end() - 2 not in tiers and (close in openings or tight_bars(following)):
                return True
        return bool(doubt and _PRICES.match(line, start, end))

    best: list[str] = []
    for doubt in range(3):
        pieces = _literals(line, after=after, refused=refused)
        kept = [piece[0] if piece.groupdict().get("math") else piece[0].replace(r"\|", "|") for piece in pieces]
        number = count()
        cells = _split_table_row(_replaced(line, pieces, lambda piece: f"\0{next(number)}\0"))
        if not doubt or len(best) < len(cells) <= width:
            best = [_MARK.sub(lambda mark: kept[int(mark[1])], cell) for cell in cells]
        if len(best) >= width:
            break
    return best


def _marks(header: str, delimiter: str) -> list[str]:
    """The column marks of the table these two lines start, none when they start no table."""
    marks = [] if _NO_ROW.match(header) or not _DELIMITER.fullmatch(delimiter) else _split_table_row(delimiter)
    return marks if len(_cells(header, len(marks))) == len(marks) else []


def _definition(line: str, below: Iterator[str]) -> Optional[_Definition]:
    """The definition ``line`` starts, with what it takes of the lines ``below`` in its paragraph: its address and its
    title may each start one, and a title still open after those is read to its end. A word is no address:
    `[10:00]: lunch` is prose."""
    read = [line, *islice(below, 2)]
    if title := _TITLED.match("".join(read)):
        ends, rest = set("()" if title["sign"] == "(" else title["sign"]), title.string[title.end():]
        while rest and ends.isdisjoint(_ESCAPED.sub("", rest)):
            read.append(rest := next(below, ""))
    found = _DEFINITION.match("".join(read))
    address = (found["angled"] or found["bare"]) if found else ""
    if not address or not (found["angled"] or re.search(r"[/#?:]|\.\w", address)):
        return None
    return _Definition(_name(found["label"]), address if _OPENS.match(address) else "", found[0])


def _pre(info: str, code: str) -> str:
    """A code block. Its first line is dropped only as a language's name."""
    named = re.fullmatch(r"[A-Za-z0-9_-]*", info.strip())
    return f"<pre>{_escape_html(code if named else f'{info.strip()}{chr(10)}{code}')}</pre>"


def _literal(piece: re.Match) -> tuple[str, str]:
    """A formula, code span or escaped character: as shown, as written. A code span's line ends are spaces."""
    code = piece.groupdict().get("code")
    if code is None:
        return _escape_html(piece[0]), piece[0]
    code = re.sub(r"\n[ \t]*(?:>[ \t]*)*", " ", code)
    if code[:1] == code[-1:] == " " and code.strip(" "):  # the padding of a span that holds a backtick
        code = code[1:-1]
    return f"<code>{_escape_html(code)}</code>", piece[0]


def _prose(units: list[_Unit], kept: list[tuple[str, str]]) -> Iterable[tuple[str, Any]]:
    """The blocks of the units between two that stand alone, their literals set aside in ``kept``: a code span within
    its paragraph; a formula over any of them, but not from a list item into the next. What a literal covers is its
    text, a definition too; none starts in a definition."""
    ends, source = list(accumulate(len(unit.written) for unit in units)), "".join(unit.written for unit in units)

    def after(at: int) -> int:
        number = bisect_right(ends, at)
        return ends[number] if units[number].kind == "definition" else at

    def refused(formula: re.Match) -> bool:
        first, last = bisect_right(ends, formula.start()), bisect_right(ends, formula.end() - 1)
        inside = units[first + 1:last + 1]
        if any(unit.item is not None and unit.item < units[first].column for unit in inside):
            return True
        # Over a blank line `$$` is a formula's only as a display: the opening one alone on its line, or ending it with
        # the closing one alone. Else these are the prices of two paragraphs, and what is between them is read.
        bare = [unit.written.strip().lstrip("> \t") for unit in units[first:last + 1]]  # without a quote's marks
        return formula[0][0] == "$" and "" in bare[1:] and not (
            bare[0] == "$$" or bare[-1] == "$$" and formula[0][2:].lstrip(" \t")[0] == "\n")

    pieces = _literals(source, [ends[number - 1] for number, unit in enumerate(units) if number and unit.fresh],
                       after, refused)
    crossed = {number for piece in pieces  # the units a literal leads on from
               for number in range(bisect_right(ends, piece.start()), bisect_right(ends, piece.end() - 1))}

    start, first, pieces = 0, 0, pieces[::-1]
    for number, unit in enumerate(units):
        if number in crossed or (number + 1 < len(units) and not units[number + 1].fresh
                                 and units[number + 1].kind == unit.kind != "definition"):
            continue
        kinds, text = {unit.kind for unit in units[first:number + 1]}, ""
        while pieces and pieces[-1].start() < ends[number]:
            piece = pieces.pop()
            kept.append(_literal(piece))
            text += f"{source[start:piece.start()]}\0{len(kept) - 1}\0"
            start = piece.end()
        text += source[start:ends[number]]
        yield (unit.kind, unit.value if unit.kind == "definition" else text) if len(kinds) == 1 else ("text", text)
        start, first = ends[number], number + 1


def _blocks(text: str) -> tuple[list[tuple[str, Any]], list[tuple[str, str]]]:
    """The answer's blocks in order: ``gap`` (blank lines), ``text`` and ``quote`` (a paragraph, an item or a heading,
    marks standing for its literals), ``code`` (what its line opens with, its HTML, its line end), ``table`` and
    ``definition``; and those literals. Blocks are found first, so code, a heading or a table is never a formula's. A
    fence closes where the app closes it, at the latest with the list item or the quote that holds it; a line indented
    by four columns more than what holds it is code where a paragraph may start, and that paragraph's own elsewhere."""
    lines = re.findall(r".*\n|.+", text)
    units: list[_Unit] = []
    items: list[int] = []
    quoted: list[int] = []  # and of those inside the quote
    index, opens = 0, True  # whether a paragraph, and so a definition or indented code, may start here
    quoting = False  # whether the paragraph above is a quote's

    def held(at: int) -> Optional[str]:
        """What the block starting at ``index`` reads of a later line, None where the item or the quote that holds the
        block has ended."""
        if lines[at].strip() and _indent(lines[at]) < column:
            return None
        body = _inside(lines[at], column)
        if quote:
            marks = _QUOTE.match(body)
            body = body[marks.end():] if marks else None
            if body is None or body.strip() and _indent(body) < inner:
                return None
            body = _inside(body, inner)
        return body

    def below() -> Iterator[str]:
        """The later lines of the paragraph the line at ``index`` stands in."""
        for following in range(index + 1, len(lines)):
            inside = held(following)
            if inside is None and not _LIST_MARK.match(lines[following]):  # a paragraph may drop what holds it
                inside = lines[following]
            if inside is None or not inside.strip() or _BREAK.match(inside):
                return
            yield inside

    while index < len(lines):
        line = lines[index]
        if not line.strip():
            units.append(_Unit("gap", line, fresh=not units or units[-1].kind != "gap"))
            index, opens, quoting = index + 1, True, False
            quoted.clear()
            continue
        wide, nested, above = line.expandtabs(4), bool(items), (items[:], quoted[:])
        column, listed = _column(wide, items)
        body = wide[column:] if listed else _inside(line, column)
        begins, item = listed and (nested or _BREAK.match(wide)), _indent(line) if listed else None
        quote, inner, within = _QUOTE.match(wide, column), 0, False
        start = quote.end() if quote else column
        if quote and (said := wide[start:]).strip():
            nested = bool(quoted)
            inner, within = _column(said, quoted)
            if within and not listed:
                begins, item = nested or _BREAK.match(said), start + _indent(said)
            start += inner
        begins = bool(opens or begins or quote and not quoting)  # a block of its own, whatever is above it
        said = wide[start:] if quote else body
        fresh = bool(begins or _BREAK.match(said) or not said.strip())
        if not (fresh or listed or within):  # a paragraph's own line ends no item it stands in, wherever it starts
            items[:], quoted[:] = above
        fence = _FENCE.match(wide, start)
        if fence:
            closing = re.compile(rf" {{0,3}}{fence[1][0]}{{{len(fence[1])},}}\s*")
            code, end = [], ""
            index += 1
            while index < len(lines) and (inside := held(index)) is not None:
                index += 1
                if closing.fullmatch(inside):
                    end = "\n" if lines[index - 1].endswith("\n") else ""
                    break
                code.append(_inside(lines[index - 1], column if quote else fence.start(1)))
            units.append(_Unit("code", (wide[:fence.start(1)], _pre(fence[2], "".join(code)), end), alone=True))
            opens, quoting = True, False
            continue
        if begins and _indent(said) >= 4:  # in a quote it keeps the quote's marks, as a fence's lines do
            code, length = [body if quote else _inside(body, 4)], 1
            for following in range(index + 1, len(lines)):
                inside = held(following)
                if inside is None or inside.strip() and _indent(inside) < 4:
                    break
                code.append(_inside(lines[following], column if quote else column + 4))
                length = len(code) if inside.strip() else length
            index += length
            end = "\n" if lines[index - 1].endswith("\n") else ""
            units.append(_Unit("code", (wide[:column], _pre("", "".join(code[:length]).removesuffix("\n")), end),
                               alone=True))
            opens, quoting = True, False
            continue
        definition = _definition(said, below()) if _LABEL.match(said) else None
        if definition and (definition.internal or opens and not listed and not quote):
            length = definition.source.count("\n") + (not definition.source.endswith("\n"))
            # Keep physical prefixes for a definition-shaped line inside actual literal code or math.
            definition = definition._replace(source="".join(lines[index:index + length]))
            units.append(_Unit("definition", definition, begins, column=start if inner else column, item=item))
            index += length
            continue
        marks = _marks(body, _inside(lines[index + 1], column)) if index + 1 < len(lines) else []
        if marks:
            if listed:  # its item's mark stays before it
                units.append(_Unit("text", wide[:column], column=column, item=item))
            delimiter, index = index + 1, index + 2
            while (index < len(lines) and lines[index].strip() and not _NO_ROW.match(_inside(lines[index], column))
                   and not (_indent(lines[index]) < column and _LIST_MARK.match(lines[index]))):  # the next item
                index += 1
            written = [body.strip(), *(row.strip() for row in lines[delimiter:index])]
            units.append(_Unit("table", _Table(written, [_cells(row, len(marks)) for row in (written[0], *written[2:])],
                                               marks, "\n" if lines[index - 1].endswith("\n") else ""), alone=True))
            opens, quoting = True, False
            continue
        units.append(_Unit("quote" if line.lstrip().startswith(">") else "text", line, fresh,
                           bool(_SECTION.match(said)), start if inner else column, item))
        quoting = bool(quote) or quoting and not fresh
        index, opens = index + 1, bool(_ALONE.match(said)) or not said.strip()

    blocks: list[tuple[str, Any]] = []
    kept: list[tuple[str, str]] = []
    for _, run in groupby(enumerate(units), key=lambda unit: unit[0] if unit[1].alone else -1):
        between = [unit for _, unit in run]
        blocks.extend([between[0][:2]] if between[0].kind in ("code", "table") else _prose(between, kept))
    return blocks, kept


class _Reading:
    """One answer's prose and cells as message HTML. A piece no later step reads is set aside, a mark standing for it
    until the end; links and emphasis are read in what is left."""

    def __init__(self, found: dict[str, str], kept: list[tuple[str, str]]):
        self.found = found  # the address of each name defined
        self.used: set[str] = set()  # the names a reference used
        self.kept = kept  # each piece set aside: as shown, as written

    def keep(self, shown: str, written: str = "") -> str:
        self.kept.append((shown, written))
        return f"\0{len(self.kept) - 1}\0"

    def restored(self, text: str, side: int = 0) -> str:
        return _MARK.sub(lambda mark: self.restored(self.kept[int(mark[1])][side], side), text)

    def aside(self, source: str) -> str:
        return _replaced(source, _literals(source), lambda piece: self.keep(*_literal(piece)))

    def address(self, link: re.Match) -> str:
        """Where a link leads: its own address, else its name's or its words' definition; "" when it is no link."""
        own = link["angled"] or link["bare"]
        if own:
            return re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", self.restored(own, 1))
        name = _name(self.restored(link["name"] or link["label"], 1))
        self.used.update({name} & self.found.keys())
        return self.found.get(name, "")

    def links(self, text: str, inside: bool = False) -> str:
        """``text`` with its links set aside. One to a saved row, or ``inside`` another's words, is its words alone."""
        out, at = [], 0
        while link := _LINK.search(text, at):
            address = self.address(link) if link["label"].strip() else ""
            if not address:  # the bracket is text, and what follows it is read on
                out.append(text[at:link.start() + 1])
                at = link.start() + 1
                continue
            row = re.fullmatch(_ROW, address)
            words = self.links(link["label"], inside or not row)
            out.append(text[at:link.start()])
            out.append(words if inside or row else self.keep(
                f'<a href="{_escape_html(address).replace(chr(34), "&quot;")}">{self.emphasis(words)}</a>'))
            at = link.end()
        return "".join(out) + text[at:]

    def emphasis(self, text: str) -> str:
        """Bold and italic as the app reads them: a mark beside a space is a sign (`2 * 3 * 4`), `**` after punctuation
        closes nothing before a word (`f(**a,**b)`), and no pair reaches over a `**` that can only open (`**kwargs`).
        Scripts written without spaces have none around a mark (`这是*重要*的`), while `цена*вес` stays a product. A pair
        holding one tag of another pair's two stays as written: Telegram refuses HTML that is not nested."""
        def pair(opening: str, closing: str):
            def tagged(match: re.Match) -> str:
                inner, rest = match[1], None
                while rest != inner:
                    rest, inner = inner, re.sub(r"<([bi])>[^<]*</\1>", "", inner)
                return match[0] if "<" in inner else opening + match[1] + closing
            return tagged

        bold, italic = pair("<b>", "</b>"), pair("<i>", "</i>")
        text = _BARE_URL.sub(lambda url: self.keep(url[0]), _escape_html(text))
        text = re.sub(r"\*{4,}", lambda run: self.keep(run[0]), text)  # a run that would split into competing marks
        text = re.sub(rf"\*\*\*(?=\S){_PAIRED}(?<=\S)\*\*\*", pair("<b><i>", "</i></b>"), text)
        text = re.sub(rf"\*\*(?=\S){_PAIRED}(?:(?<=\w)\*\*|(?<=\S)\*\*(?![A-Za-z0-9_]))", bold, text)
        text = re.sub(r"(?<!\w)__(?=\S)([^_\n]+?)(?<=\S)__(?!\w)", bold, text)
        text = re.sub(rf"(?<!\*)(?<!{_SPACED})(?:(?<!\w)\*(?=\S)|\*(?=\w))([^*\n]+?)(?<=\S)\*(?!\*|{_SPACED})", italic, text)
        return re.sub(r"(?<!\w)_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)", italic, text)

    def text(self, source: str) -> str:
        """Lines of prose, their literals set aside: a heading in bold, a task's box, a list's bullet."""
        lines = []
        for line in source.split("\n"):
            if heading := re.match(r"(\s*)#{1,6}\s+(.+)$", line):
                line = heading[1] + self.keep("<b>") + heading[2] + self.keep("</b>")
            elif task := re.match(r"(\s*)(?:[-*+]|\d+\.)\s+\[([ xX])\]\s+(.+)$", line):
                line = f"{task[1]}{'☐' if task[2] == ' ' else '☑'} {task[3]}"
            else:
                line = re.sub(r"^(\s*)[*-]\s+", r"\1• ", line)
            lines.append(line)
        return self.restored(self.emphasis(self.links("\n".join(lines))))

    def cell(self, source: str, pipe: str = "|") -> str:
        """A cell's inline HTML, a ``|`` of its text written as ``pipe``."""
        return self.restored(self.emphasis(self.links(self.aside(source).replace("|", self.keep(pipe, "|")))))

    def native(self, table: _Table) -> str:
        """The table with every cell whole, a surplus one in a column of its own; "" where Telegram's hold no such."""
        width = max(map(len, table.rows))
        if len(table.rows) < 2 or width > _RICH_TABLE_COLUMNS:
            return ""
        aligns = ["center" if mark[0] == mark[-1] == ":" and len(mark) > 1 else "right" if mark[-1] == ":" else "left"
                  for mark in table.marks] + ["left"] * (width - len(table.marks))

        def line(row: list[str], tag: str, rest: str = "") -> str:  # Telegram hides a cell without text
            return "<tr>" + "".join(f'<{tag} align="{align}"{rest}>{self.cell(cell) or "&nbsp;"}</{tag}>' for align, cell
                                    in zip(aligns, row + [""] * (width - len(row)))) + "</tr>"

        body = "".join(line(row, "td", ' valign="top"') for row in table.rows[1:])
        return f"<table bordered compact>{line(table.rows[0], 'th')}{body}</table>"

    def ordinary(self, table: _Table) -> list[str]:
        """The table in ordinary messages: ``telegram_api``'s grid for plain cells it cuts nothing of, else the header
        once in bold and each row a paragraph of whole cells. Use the shortest pipe divider absent from the displayed
        cells: `a | b || c` keeps the pipe in code or math intact."""
        if (len(table.rows) <= _TABLE_MAX_ROWS and max(map(len, table.rows)) <= _TABLE_MAX_COLUMNS
                and all(len(cell) <= _TABLE_MAX_CELL_CHARS and "|" not in cell and self.cell(cell) == _escape_html(cell)
                        for row in table.rows for cell in row)):
            return [_table_html(table.lines) + table.end]
        rows, parts = [[self.cell(cell, r"\|") for cell in row] for row in table.rows], " | "
        while any(parts in f" {_telegram_html_to_plain(cell)} " for row in rows for cell in row):
            parts = f"{parts[:-1]}| "
        head, *body = map(parts.join, rows)
        return ["<b>" + re.sub(r"</?b>", "", head) + "</b>\n\n", *(f"{row}\n\n" for row in body)]


def _rich_text(value: str) -> str:
    """Ordinary message HTML as Rich HTML blocks, which show no line break or indent of their own."""
    blocks: list[str] = []
    for piece in re.split(r"(<pre>.*?</pre>)", value, flags=re.DOTALL):
        if piece.startswith("<pre>"):
            blocks.append(piece)
            continue
        paragraphs: list[str] = []
        for paragraph in re.split(r"\n(?:[ \t]*\n)+", piece.rstrip()):
            if paragraphs and paragraphs[-1].count("<") != 2 * paragraphs[-1].count("</"):  # a tag is open over the gap
                paragraphs[-1] += f"\n\n{paragraph}"
            else:
                paragraphs.append(paragraph)
        for paragraph in paragraphs:
            lines = paragraph.strip("\n").split("\n")
            if "".join(lines).strip():
                blocks.append("<p>" + "<br>".join(
                    re.sub(r"^[ \t]+", lambda pad: "&nbsp;" * len(pad[0].expandtabs(4)), line) for line in lines) + "</p>")
    return "".join(blocks)


def rich_message_parts(text: str, limit: int = _TELEGRAM_TEXT_LIMIT) -> list[tuple[str, Optional[list[str]]]]:
    """The messages of an answer that holds a table, none for one that does not: ``(html, None)`` an ordinary message,
    ``(rich html, ordinary)`` a rich one with the ordinary messages that say the same if Telegram refuses it. Text beside
    a table shares its message while both fit an ordinary one; a table no rich message holds (a header alone, too many
    columns, rows or characters) goes whole in ordinary messages, never inside a rich one."""
    blocks, kept = _blocks(text.replace("\0", "").replace("\r\n", "\n").replace("\r", "\n"))
    if not any(kind == "table" for kind, _ in blocks):
        return []
    found: dict[str, str] = {}
    for kind, value in blocks:
        if kind == "definition" and value.address:
            found.setdefault(value.name, value.address)
    reading = _Reading(found, kept)
    read: list[tuple[str, Any]] = []
    for kind, value in blocks:
        if kind in ("text", "quote"):
            value = reading.text(value)
        elif kind == "code":
            opening, html, end = value
            value = reading.text(opening + reading.keep(html)) + end
        elif kind == "table":
            value = (reading.native(value), reading.ordinary(value))
        if kind in ("text", "quote") and read and read[-1][0] == kind:  # the lines between two blank ones go together
            value = read.pop()[1] + value
        read.append((kind, value))

    parts: list[tuple[str, Optional[list[str]]]] = []
    apart: list[str] = []  # ordinary blocks up to the last table no rich message holds
    beside: list[str] = []  # and those after it, which the next table's message may take
    rich = ""  # the open rich message, once a table is in it

    def fits(value: str, characters: int = limit) -> bool:
        blocks_in_it = len(re.findall(r"<(?:p|pre|table|tr)\b", value))  # and the label is one more
        return _u16len(_telegram_html_to_plain(value)) <= characters and blocks_in_it < _RICH_BLOCK_LIMIT

    def close() -> None:
        nonlocal rich
        messages = _pack_html(apart + beside, limit)
        parts.extend([(rich, messages)] if rich else [(message, None) for message in messages])
        apart.clear()
        beside.clear()
        rich = ""

    last = ""
    for kind, value in read:
        if kind == "definition":
            if value.address and (value.name in reading.used or value.internal):
                continue
            value = _escape_html(value.source)
        elif kind == "gap" and last in ("", "gap"):  # a definition between two blank lines is gone
            continue
        last = kind
        if kind != "table":
            if rich and not fits(rich + _rich_text(value)):
                close()
            beside.append(value)
            rich += _rich_text(value) if rich else ""
            continue
        table, ordinary = value
        if not table or not fits(table, _RICH_TEXT_LIMIT - _TELEGRAM_TEXT_LIMIT + limit):
            if rich:
                close()
            apart.extend([*beside, *ordinary])
            beside.clear()
            continue
        if rich and not fits(rich + table):
            close()
        if not rich:
            *done, near = _pack_html(beside, limit) or [""]  # the last message before the table is the one it may join
            parts.extend((message, None) for message in [*_pack_html(apart, limit), *done])
            apart.clear()
            beside[:] = [near]
            rich = _rich_text(near)
            if not fits(rich + table):
                rich = ""
                close()
        beside.extend(ordinary)
        rich += table
        if not fits(rich):
            close()
    close()
    return parts
