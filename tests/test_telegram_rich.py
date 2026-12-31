"""An answer's tables as Telegram's own, and the ordinary messages that say the same (telegram_rich.py): text to text."""
from __future__ import annotations

import html
import re
import sys

import pytest

from skills.telegram.lib import telegram_api as api
from skills.telegram.lib.telegram_rich import rich_message_parts

_ROW = "row:1@2026-01-01T10:00:00+00:00#123456abcdef"
_SAMPLE = "| a | b |\n| - | - |\n| 1 | 2 |\n"
_REAL = "| real | cell |\n| - | - |\n| 1 | whole |\n"


def _words(value):
    """What a reader sees of message HTML, line by line."""
    seen = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br>|</p>|</pre>|</tr>", "\n", value))).replace("\xa0", " ")
    return [line for line in seen.split("\n") if line.strip()]


def _cells(rich, tag="td"):
    return re.findall(rf"<{tag} [^>]*>(.*?)</{tag}>", rich)


def _beside(source):
    """``source`` as the ordinary messages of an answer with a table under it say it."""
    [(_rich, ordinary)] = rich_message_parts(f"{source}\n\n{_SAMPLE}")
    text = "".join(ordinary)
    return text[:text.index("<pre>a   | b\n")].rstrip("\n")


def _calls(source):
    """The messages of ``source``, and how many calls of the renderer's own functions they took."""
    made, before = 0, sys.getprofile()

    def profile(frame, event, _arg):
        nonlocal made
        made += event == "call" and frame.f_code.co_filename == rich_message_parts.__code__.co_filename

    sys.setprofile(profile)
    try:
        parts = rich_message_parts(source)
    finally:
        sys.setprofile(before)
    return parts, made


@pytest.mark.parametrize("source", [
    "", "a | b", "a | b\n- | c\n", "- a | b\n---\n", "| a | b |\n| - |\n", f"```\n{_SAMPLE}```\n", f"~~~ x | y\n{_SAMPLE}~~~\n",
    f"```\n{_SAMPLE}", f"````\n```\n{_SAMPLE}```\n", "".join(f"    {line}\n" for line in _SAMPLE.splitlines()),
    "".join(f"> {line}\n" for line in _SAMPLE.splitlines()),
])
def test_an_answer_without_a_table_is_left_to_the_ordinary_conversion(source):
    assert rich_message_parts(source) == []


def test_the_text_beside_a_table_reads_as_the_ordinary_message_does():
    beside = ("# шагов\n\n2. два\n4. четыре\nодна\nдве\n- a < b\n  - вложенный\n- [x] готово\n\n```sh\nls\n\npwd\n```\n"
              "> цитата\n\n**да** `код` [пост](https://example.org/a_b)\n")
    [(rich, _ordinary)] = rich_message_parts(f"{beside}\n{_REAL}\nпосле")
    before, table, after = re.split(r"(<table .*</table>)", rich)
    [ordinary] = api.message_chunks(beside + "\nпосле")
    assert _words(before + after) == _words(ordinary)
    assert "<b>шагов</b>" in before and "2. два<br>4. четыре<br>одна<br>две<br>• a &lt; b" in before
    assert "<pre>ls\n\npwd\n</pre>" in before and '<a href="https://example.org/a_b">пост</a>' in before
    assert _cells(table, "th") == ["real", "cell"] and _cells(table) == ["1", "whole"]


def test_every_cell_stays_whole_and_literal():
    cells = ["d" * 60, r"a \| b", "$20 и $50", "< 50 мс", "==", r"\|\|", "[^1]", "mcp__x__", "2 * 3 * 4", "- x", "# y",
             "f(**kwargs, **options)", f"[заметка]({_ROW})", "**жирный** `код`", "Use **kwargs and **bold** here.",
             "[docs][web]", ""]
    shown = ["d" * 60, "a | b", "$20 и $50", "&lt; 50 мс", "==", "||", "[^1]", "mcp__x__", "2 * 3 * 4", "- x", "# y",
             "f(**kwargs, **options)", "заметка", "<b>жирный</b> <code>код</code>", "Use **kwargs and <b>bold</b> here.",
             '<a href="https://example.org/a/_b_/c">docs</a>', "&nbsp;"]  # Telegram hides a cell without text
    head = "| " + " | ".join(f"h{n}" for n in range(len(cells))) + " |\n" + "|---" * len(cells) + "|\n"
    body = ("| " + " | ".join(cells) + " | лишняя |\n") * 31
    [(rich, ordinary)] = rich_message_parts(head + body + "\n[web]: https://example.org/a/_b_/c\n")
    assert rich.startswith("<table bordered compact><tr><th ") and rich.count("<tr>") == 32
    assert _cells(rich.rpartition("<tr>")[2]) == [*shown, "лишняя"]
    # Refused, the same words go as paragraphs: the header once, and a cell's own pipe told from a column's.
    whole = "\n".join(ordinary)
    assert whole.count("h0") == 1 and whole.count("d" * 60) == 31 and r"a \| b | $20 и $50" in whole
    assert re.findall(r' align="(\w+)"', rich_message_parts("| a | b | c |\n| :- | -: | :-: |\n| 1 | 2 | 3 |")[0][0]) == [
        "left", "right", "center"] * 2


def test_what_no_rich_message_holds_goes_whole_and_apart_in_ordinary_messages():
    long, huge = "слово " * 12, "слово " * 1500
    over = {  # more columns, blocks or characters than one holds, or no row at all: Telegram's own table needs one
        "columns": ("|" + "a|" * 21 + "\n|" + "-|" * 21 + "\n|" + "1|" * 21 + "\n", "1", 21),
        "blocks": ("| a |\n| - |\n" + "| 1 |\n" * 700, "1", 700),
        "characters": (f"| a | b |\n| - | - |\n| {'y' * 33_000} | z |\n", "y", 33_000),
        "no rows": (f"| {huge}| end |\n| --- | --- |\n", "слово", 1500)}
    for name, (table, mark, count) in over.items():
        first, *middle, last = rich_message_parts(f"{_REAL}\n{table}\n{_REAL}")
        assert first[1] and "whole" in first[0] and last[1] and "whole" in last[0], name  # its neighbours stay tables
        assert middle and all(ordinary is None and api._u16len(text) <= 4096 for text, ordinary in middle), name
        text = "".join(re.sub(r"</?b>", "", text) for text, _ in middle)
        assert text.count(mark) == count and "…" not in text and mark not in (first[0] + last[0]).replace(">1<", ""), name
    assert rich_message_parts(f"| {long}| **b** |\n| --- | --- |\n") == [(f"<b>{long.strip()} | b</b>\n\n", None)]
    header = "| только шапка |\n| --- |\n"
    assert rich_message_parts(header) == [(chunk, None) for chunk in api.message_chunks(header)]
    # Five hundred blocks are Telegram's limit for a whole message, however short its tables are.
    many = rich_message_parts("| a |\n| - |\n| 1 |\n\n" * 400)
    assert len(many) > 1 and all(len(re.findall(r"<(?:table|tr)\b", rich)) < 500 for rich, _ in many)


def test_text_joins_a_table_only_while_both_fit_an_ordinary_message():
    for limit in (4096, 4000):  # a source label takes its own share
        near, far = (rich_message_parts(f"{'x' * size}\n\n{_REAL}", limit) for size in (limit - 40, limit))
        assert [ordinary is None for _, ordinary in near] == [False] and near[0][0].startswith("<p>xxx")
        assert [ordinary is None for _, ordinary in far] == [True, False] and far[1][0].startswith("<table ")
    # A table larger than an ordinary message goes alone, its ordinary form in as many messages as it takes.
    before, (rich, ordinary), after = rich_message_parts(f"до\n\n| a | b |\n| - | - |\n| {'y' * 9000} | конец |\n\nпосле")
    assert (before, after) == (("до\n\n", None), ("\nпосле", None))
    assert rich.count("y") == "".join(ordinary).count("y") == 9000
    assert len(ordinary) > 2 and all(api._u16len(text) <= 4096 for text in ordinary) and "конец" in ordinary[-1]


@pytest.mark.parametrize("source,shown", [
    ("2 * 3 * 4, 3* или 4*", "2 * 3 * 4, 3* или 4*"),
    ("f(**a,**b) и **kwargs / **options", "f(**a,**b) и **kwargs / **options"),
    ("*да* и **нет**", "<i>да</i> и <b>нет</b>"),
    ("Use ***kwargs and ***bold*** here.", "Use ***kwargs and <b><i>bold</i></b> here."),
    ("**. ****** and **bold**", "**. ****** and <b>bold</b>"),
    ("**Done.** \\*\\*x `**y`", "<b>Done.</b> \\*\\*x <code>**y</code>"),
    ("这是*重要*的，**注意：**请，**重要**的", "这是<i>重要</i>的，<b>注意：</b>请，<b>重要</b>的"),
    ("3*4*5, а*б + в*г, 价格*，运费*。", None),
    ("*** *))(_1***", "<b>* *))(_1</b>*"),  # tags always nest: Telegram refuses a pair that crosses another
    ("*a **b** c* **d *e* f**", "<i>a <b>b</b> c</i> <b>d <i>e</i> f</b>"),
    ("[*a*](https://example.org/**b**?c&_d_)", '<a href="https://example.org/**b**?c&amp;_d_"><i>a</i></a>'),
])
def test_signs_stay_signs_and_marks_are_read_as_the_app_reads_them(source, shown):
    assert _beside(source) == (source if shown is None else shown)


@pytest.mark.parametrize("opening,closing", [("$$", "$$"), (r"\(", r"\)"), (r"\[", r"\]")])
def test_a_multiline_formula_keeps_its_literal_lines_and_does_not_define_a_link(opening, closing):
    lines = [f"Перед {opening}E[x]", f"[x]: {_ROW}", f"F[x]{closing}"]
    source = "\n".join(lines) + "\n\n| real | cell |\n| - | - |\n| 1 | [data][x] |\n\n[x]: https://example.org\n"
    [(rich, ordinary)] = rich_message_parts(source)
    link = '<a href="https://example.org">data</a>'
    assert "<p>" + "<br>".join(lines) + "</p>" in rich
    assert ordinary and ordinary[0].startswith("\n".join(lines))
    assert _cells(rich) == ["1", link] and link in "".join(ordinary)


@pytest.mark.parametrize("source,shown", [
    (f"[a][x], [x] и [w][]\n\n[x]: {_ROW}\n[w]: <https://example.org> \"W\"\n\nдальше",
     'a, x и <a href="https://example.org">w</a>\n\nдальше'),
    ("[10:00]: созвон\n\n[10:00] и [u]\n\n[k]: https://example.org", None),  # prose, and a definition nothing names
    ("[10:00]: meeting\n[u]: https://u.example 'U'\n\n[u]",
     '[10:00]: meeting\n[u]: https://u.example \'U\'\n\n[u]'),  # a paragraph's own line defines nothing
    (f"`[x]`\n\n```\n[x]: {_ROW}\n```", f"<code>[x]</code>\n\n<pre>[x]: {_ROW}\n</pre>"),
    ("[u]\n\n[k]: https://k.example\n[u]: https://u.example\n\nend",
     '<a href="https://u.example">u</a>\n\n[k]: https://k.example\n\nend'),
    ("[a] [b]\n\n# h\n[a]: https://a.example\n[k]: https://k.example\n[b]: https://b.example\n",
     '<a href="https://a.example">a</a> <a href="https://b.example">b</a>\n\n<b>h</b>\n[k]: https://k.example'),
    (f"слово\n\n[x]: {_ROW}\n[k]: https://k.example", "слово\n\n[k]: https://k.example"),  # a saved row's never shows
])
def test_a_reference_finds_its_definition_and_what_defines_nothing_stays(source, shown):
    assert _beside(source) == (source if shown is None else shown)


@pytest.mark.parametrize("definition", [
    f"> [saved]: {_ROW}", f"> [saved]:\n>   <{_ROW}>\n>   'Context'", f"- [saved]:\n  {_ROW}",
    f"Price $$ per kit\n\n[saved]: {_ROW}\n\nDelivery $$ in town",
    f"> - [saved]: {_ROW}", f"1. > - [saved]:\n   >   {_ROW}\n   >   'Con\n   >   text'",
    f"- $$\n- [saved]: {_ROW}\n  $$",
    f"- `\n- [saved]: {_ROW}\n  `", f"[saved]: <{_ROW}> \"Context\nof \\\"it\\\"\nall\"",
])
def test_nonliteral_saved_definitions_do_not_expose_the_address(definition):
    [(rich, ordinary)] = rich_message_parts(f"See [inventory][saved].\n\n{_REAL}\n{definition}")
    for shown in (rich, "".join(ordinary)):
        assert "See inventory." in shown and "[saved]" not in shown and _ROW not in shown and "Context" not in shown
        if definition.startswith("Price"):
            assert "Price $$ per kit" in shown and "Delivery $$ in town" in shown


@pytest.mark.parametrize("source,shown", [
    (f'[a]({_ROW} "x\ny") [w](https://w.example \'x\n[a]({_ROW})\') b', 'a <a href="https://w.example">w</a> b'),
    (f"> [a](<{_ROW}>\n> (x\n> y)) b", "&gt; a b"), (f"> > [a](\n> > {_ROW}\n> > ) b", "&gt; &gt; a b"),
    (f"-     [a]({_ROW})", f"• <pre>[a]({_ROW})</pre>"),
    (f'`[a]({_ROW} "x\ny")` [a]({_ROW})', f'<code>[a]({_ROW} "x y")</code> a'),
    ("[w]\n\n[w]: https://w.example \"x\ny\"\nb", '<a href="https://w.example">w</a>\n\nb'),
    ("[w][first] [v][second]\n\n[first]: https://w.example\n  \"x\ny\"\n[second]: https://v.example\nb",
     '<a href="https://w.example">w</a> <a href="https://v.example">v</a>\n\nb'),
    ('[w](https://w.example "x\n\ny")', None), ("[w]\n\n[w]: https://w.example \"x\n\ny\"", None),  # no blank
])
def test_a_links_address_and_title_wrap_within_its_paragraph_and_are_never_shown(source, shown):
    assert _beside(source) == (source if shown is None else shown)


@pytest.mark.parametrize("table", ["", _SAMPLE])
def test_each_line_that_looks_like_a_label_costs_the_same_and_a_wrapped_definition_under_them_is_found(table):
    calls = {}
    for lines in (125, 250, 500):
        said = "".join(f"[{number // 60:02}:{number % 60:02}]: lunch with all\n" for number in range(lines))
        wrapped = '[x]:\n  <https://example.org>\n  "Kept\n  under\n  one\n  roof"\n'
        parts, calls[lines] = _calls(f"See [notes][x].\n\n{said}\n{wrapped}\n{table}")
        shown = "".join(message for message, _ in parts)
        assert bool(parts) == bool(table) and "roof" not in shown
        if table:
            assert '<a href="https://example.org">notes</a>' in shown and shown.count("lunch") == lines
    assert calls[500] <= 2 * calls[250] <= 4 * calls[125]  # no line reads the rest of its paragraph


@pytest.mark.parametrize("source,shown", [
    ("**A** ($$): [w](https://w.example)\n\n**B** ($$)",
     '<b>A</b> ($$): <a href="https://w.example">w</a>\n\n<b>B</b> ($$)'),
    ("**A** $$\n\n*b*\n\n$$, **B**", "<b>A</b> $$\n\n<i>b</i>\n\n$$, <b>B</b>"),
    (f"**A** $$a, [w](https://w.example).\n\n**B** b$$, [n]({_ROW}).",
     '<b>A</b> $$a, <a href="https://w.example">w</a>.\n\n<b>B</b> b$$, n.'),
    (f"> **A** $$a [n]({_ROW})\n>\n> **B** b$$", "&gt; <b>A</b> $$a n\n&gt;\n&gt; <b>B</b> b$$"),
    ("Итог $$*a*$$, $$x *a*\n\n*b* y$$ и", "Итог $$*a*$$, $$x <i>a</i>\n\n<i>b</i> y$$ и"), ("Итог $$*a*\n*b*$$ и", None),
    ("Итог: $$\n*a*\n\n*b*\n$$", None), ("$$\n*a*\n\n*b*$$ и", None), ("\\[ *a*\n\n*b* \\] и", None),
    ("> $$\n> *a*\n>\n> *b*\n> $$", "&gt; $$\n&gt; *a*\n&gt;\n&gt; *b*\n&gt; $$"),
])
def test_two_paragraphs_prices_are_no_formula_and_a_display_over_a_blank_line_is(source, shown):
    assert _beside(source) == (source if shown is None else shown)


@pytest.mark.parametrize("cell,shown,plain", [
    ("[v](https://x.io/a(b(c))d)", '<a href="https://x.io/a(b(c))d">v</a>', None),
    ("[v](https://x.io/a) (b)", '<a href="https://x.io/a">v</a> (b)', None),
    ("[v](https://x.io/a(b)", '<a href="https://x.io/a(b">v</a>', None),
    ('[v](https://x.io "T")', '<a href="https://x.io">v</a>', None),
    ("[v](<https://x.io/a b> (T))", '<a href="https://x.io/a b">v</a>', None),
    ('[v](https://x.io/?a="b"&c)', '<a href="https://x.io/?a=&quot;b&quot;&amp;c">v</a>', None),
    ("[v][r]", '<a href="https://x.io/a|b">v</a>', None),
    (r"[x\|y]", '<a href="https://x.io/p">x|y</a>', r'<a href="https://x.io/p">x\|y</a>'),
    ("[data][x]", '<a href="https://x.io/x">data</a>', None),
    ("$$E[X]$$", "$$E[X]$$", None),  # a formula is no reference, whatever its brackets name
    (r"\(E[X]\) и \[P(A|B)[X]\]", r"\(E[X]\) и \[P(A|B)[X]\]", None),
    ("`a|b [X]`", "<code>a|b [X]</code>", None),
])
def test_a_link_and_a_formula_stay_whole_in_their_cell(cell, shown, plain):
    definitions = "[r]: https://x.io/a|b\n[x|y]: https://x.io/p\n[x]: <https://x.io/x>\n"
    [(rich, ordinary)] = rich_message_parts(f"| a | b |\n| - | - |\n| {cell} | tail |\n\n{definitions}")
    assert _cells(rich) == [shown, "tail"]
    assert f"{plain or shown} | tail" in "".join(ordinary)


@pytest.mark.parametrize("opens,inside,closes,code", [
    ("```", "", "```", ""), ("~~~text", "```\n", "~~~~", "```\n"), ("````md", "```\nx\n```\n", "````", "```\nx\n```\n"),
    ("```", "``` x\nstill\n", "```  ", "``` x\nstill\n"), ("```c++", "", "````", "c++\n"), ("  ```", "", "  ```", ""),
    ("~~~markdown ~/demo.md", "", "~~~", "markdown ~/demo.md\n"), ("   ~~~ x | y", "", "~~~", "x | y\n"),
])
def test_a_table_in_code_stays_code_and_the_next_one_is_a_table(opens, inside, closes, code):
    [(rich, _ordinary)] = rich_message_parts(f"{opens}\n{inside}{_SAMPLE}{closes}\n{_REAL}")
    before, table = rich.split("<table ")
    assert _words(before) == (code + _SAMPLE).splitlines() and before.count("<pre>") == 1
    assert _cells(table) == ["1", "whole"]


def test_a_list_item_holds_a_fence_or_a_table_and_ends_with_its_indentation():
    inner = "".join(f"  {line}\n" for line in _SAMPLE.splitlines())
    [(rich, _ordinary)] = rich_message_parts(f"- ```\n{inner}  ```\n- пункт\n\n{inner}\n- ```\n  не закрыт\n{_REAL}")
    assert [_cells(table) for table in rich.split("<table ")[1:]] == [["1", "2"], ["1", "whole"]]
    assert _words(rich)[:5] == ["•", *_SAMPLE.splitlines(), "• пункт"] and "<pre>не закрыт\n</pre>" in rich


@pytest.mark.parametrize("after,rows", [
    ("- Run `cat | grep`\n", 1), ("1. x | y\n", 1), ("> x | y\n", 1), ("## x | y\n", 1), ("* * *\nx | y\n", 1),
    ("```\nx | y\n```\n", 1), ("~~~ x | y\n1\n~~~\n", 1), ("\nx | y\n", 1), ("    x | y\n", 1),
    ("x | y\n", 2), ("without a pipe\n", 2), (" | x | y |\n\n- z | z\n", 2),
    ("1) x | y\n", 1), ("2. x | y\n3. z | w\n", 3), ("10) x | y\n", 2),  # of numbers only a list's first ends it
])
def test_a_table_ends_where_another_block_starts(after, rows):
    [(rich, ordinary)] = rich_message_parts(f"{_REAL}{after}")
    table, rest = rich.split("</table>")
    assert len(_cells(table)) == rows * 2 and table.count("<tr>") == rows + 1
    kept = html.unescape(re.sub(r"<[^>]+>", "", table + rest))
    assert all(word in kept for word in re.findall(r"\w+", after))  # nothing of what follows is lost
    assert all(word in "".join(ordinary) for word in re.findall(r"\w+", after))


def test_a_table_in_a_list_item_keeps_its_numbered_rows_and_ends_with_the_item():
    source = "1. список\n\n   | a | b |\n   | - | - |\n   2. Alice | 97\n   3. Bob | 91\n2. дальше | вот\n"
    [(rich, ordinary)] = rich_message_parts(source)
    assert _cells(rich) == ["2. Alice", "97", "3. Bob", "91"] and rich.endswith("</table><p>2. дальше | вот</p>")
    assert "2. Alice | 97\n3. Bob   | 91</pre>\n2. дальше | вот" in "".join(ordinary)


@pytest.mark.parametrize("tail", ["", "\n", "\nдальше\n"])
@pytest.mark.parametrize("definition,address", [
    (f"[x]: {_ROW}", ""), (f"[x]:\n{_ROW}", ""), (f"[x]: {_ROW}\n\"T\"", ""), (f"[x]:\n  <{_ROW}>\n  'T'", ""),
    ("[x]:\nhttps://example.org\n(T)", "https://example.org"),
])
def test_a_used_definition_is_gone_with_all_its_lines_wherever_it_ends(definition, address, tail):
    [(rich, ordinary)] = rich_message_parts(f"{_REAL}\n[слово][x]\n\n{definition}{tail}")
    word = f'<a href="{address}">слово</a>' if address else "слово"
    assert rich.split("</table>")[1] == f"<p>{word}</p>" + "<p>дальше</p>" * bool(tail.strip())
    assert "".join(ordinary).split("</pre>")[1].split() == [*word.split(), *tail.split()]


@pytest.mark.parametrize("source,shown", [
    # Code is a block of its own: a sign in it pairs with none in the prose around it, nor the prose's with each other.
    ("От $$ [n][x]\n\n```\n$$ [x]\n```\n\nдо $$ [n][x]", "От $$ n\n\n<pre>$$ [x]\n</pre>\n\nдо $$ n"),
    ("От \\[ [n][x]\n~~~\n\\] ` [x]\n~~~\nдо ` [n][x]", "От \\[ n\n<pre>\\] ` [x]\n</pre>\nдо ` n"),
    ("- a $$ [n][x]\n  - b\n\n    ```\n    $$ [x]\n    ```\n- c $$ [n][x]",
     "• a $$ n\n  • b\n\n    <pre>$$ [x]\n</pre>\n• c $$ n"),
    # So is a heading, and an item the next one's sibling.
    ("## $$ [n][x]\n## $$$ [n][x]", "<b>$$ n</b>\n<b>$$$ n</b>"),
    ("$$ [n][x]\n---\n$$ [n][x]", "$$ n\n---\n$$ n"),
    ("- $$ [n][x]\n- $$ *да*", "• $$ n\n• $$ <i>да</i>"),
    # A code span runs over the soft line ends of its paragraph, whatever they look like, and nothing in it is read.
    ("`a [n][x]\nb` и [n][x]", "<code>a [n][x] b</code> и n"),
    (f"[n][x] `a\n[x]: {_ROW}\nb`", f"n <code>a [x]: {_ROW} b</code>"),
    ("``a `[x]`\n2. b`` [n][x]", "<code>a `[x]` 2. b</code> n"),
    ("- `a\n  [x]` [n][x]", "• <code>a [x]</code> n"),
    ("> `a\n> [x]` [n][x]", "&gt; <code>a [x]</code> n"),
    # And it leaves that paragraph nowhere: each of these starts another block.
    ("`a\n\n[n][x]`", "`a\n\nn`"), ("`a\n- [n][x]`", "`a\n• n`"), ("- `a\n- [n][x]`", "• `a\n• n`"),
    ("`a\n> [n][x]`", "`a\n&gt; n`"), ("`a\n# [n][x]`", "`a\n<b>n`</b>"),
    ("`a\n```\n`[x]\n```\n[n][x]`", "`a\n<pre>`[x]\n</pre>\nn`"),
    # Code is found before formulas: none ends in a span, nor holds one. What only looks like a span is a formula's.
    ("От $$ [n][x]\n\n`echo $$` [n][x]", "От $$ n\n\n<code>echo $$</code> n"),
    ("$$ `[x]` [n][x] $$", "$$ <code>[x]</code> n $$"), ("$$a ``b'' [x]$$ [n][x]", "$$a ``b'' [x]$$ n"),
    # Indented code: four columns past what holds it, where a paragraph may start; its blank lines are its own.
    ("[n][x]\n\n    p[0][x] **a\n\n\t`[x]\n\n[n][x]", "n\n\n<pre>p[0][x] **a\n\n`[x]</pre>\n\nn"),
    ("# h\n    p[0][x]\n[n][x]", "<b>h</b>\n<pre>p[0][x]</pre>\nn"),
    ("- a\n\n      p[0][x]\n- [n][x]", "• a\n\n  <pre>p[0][x]</pre>\n• n"),
    ("> a\n>\n>     p[0][x]\n> [n][x]", "&gt; a\n&gt;\n<pre>&gt;     p[0][x]</pre>\n&gt; n"),
    # And not a paragraph's own line, nor an item's next paragraph, whatever its first one's lines are indented by.
    ("a\n    [n][x]", "a\n    n"), ("10. a\n\n    [n][x]", "10. a\n\n    n"),
    ("- a\nb\n\n    [n][x]", "• a\nb\n\n    n"),
    ("> 10. a\n>\n>     [n][x]", "&gt; 10. a\n&gt;\n&gt;     n"), ("> a\nb\n>     [n][x]", "&gt; a\nb\n&gt;     n"),
])
def test_blocks_are_told_apart_before_code_and_formulas_are_paired(source, shown):
    source += f"\n\n[x]: {_ROW}"
    [(rich, _ordinary)] = rich_message_parts(f"{source}\n\n{_SAMPLE}")
    assert _beside(source) == shown
    said, plain = ([line.strip() for line in _words(value)] for value in (rich.split("<table ")[0], shown))
    assert said == plain  # the rich form says the same


def test_a_formula_holds_the_lines_that_only_look_like_blocks():
    formula = f"$$\nE[x]\n\n- a[x]\n+ b*c*\n[x]: {_ROW}\n1. d\n$$"
    assert _beside(formula) == formula
    [(rich, ordinary)] = rich_message_parts(f"**a \\[x\n\ny\\] b**\n\n{_REAL}")
    assert rich.startswith("<p><b>a \\[x<br><br>y\\] b</b></p><table ")  # a tag closes in the paragraph that opened it
    assert "".join(ordinary).startswith("<b>a \\[x\n\ny\\] b</b>\n")


@pytest.mark.parametrize("low,high", [
    ("## $$ тариф [n][x]\n", "## $$$ тариф [n][x]\n"), ("$$ тариф [n][x]\n---\n", "$$ тариф [n][x]\n---\n"),
    ("От $$ [n][x]\n\n", "До $$ [n][x]\n\n"), ("- \\[ [n][x]\n\n", "- \\] [n][x]\n\n"),
])
def test_signs_over_two_tables_pair_across_neither(low, high):
    [(rich, ordinary)] = rich_message_parts(f"{low}{_REAL}\n{high}{_SAMPLE}\n[x]: {_ROW}")
    first, second, after = re.split(r"<table .*?</table>", rich)
    assert [_cells(table) for table in rich.split("<table ")[1:]] == [["1", "whole"], ["1", "2"]] and after == ""
    for said in (first, second):
        assert said.startswith("<p>") and said.endswith("</p>") and " n" in said and said.count("<p>") == 1
    assert _ROW not in rich + "".join(ordinary) and "".join(ordinary).count("<pre>") == 2


@pytest.mark.parametrize("row,grid", [
    ("| $$x$$ | 12345678901 |", "a     | b\n------+------------\n$$x$$ | 12345678901"),
    ("| $$x+y$$1234567890123 | \\(z\\) |",
     "a                    | b\n---------------------+------\n$$x+y$$1234567890123 | \\(z\\)"),
    ("| $$ | $$$ |", "a   | b\n----+----\n$$  | $$$"),  # two prices, no formula between them
])
def test_the_grid_instead_of_a_refused_table_holds_its_cells_as_written(row, grid):
    [(_rich, ordinary)] = rich_message_parts(f"| a | b |\n| - | - |\n{row}\n")
    assert ordinary == [f"<pre>{grid}</pre>\n"]


@pytest.mark.parametrize("cells,shown,parts", [
    (["`cat f | wc -l`", "$$", "$$$"], ["<code>cat f | wc -l</code>", "$$", "$$$"], " || "),
    ([r"`cat f \| wc -l`", "$$", "$$$"], ["<code>cat f | wc -l</code>", "$$", "$$$"], " || "),
    (["`a || b | c`", r"x \| y", "$$"], ["<code>a || b | c</code>", "x | y", "$$"], " ||| "),
    (["`|`", "$$a|b$$", r"\(a|b\)"], ["<code>|</code>", "$$a|b$$", r"\(a|b\)"], " || "),
    (["$$a|b$$", "($$)", "**$$$**"], ["$$a|b$$", "($$)", "<b>$$$</b>"], " | "),  # `a|b` is told from ` | `
    (["$$ и", "`echo $$`", "x"], ["$$ и", "<code>echo $$</code>", "x"], " | "),
])
def test_code_beside_prices_stays_in_its_cell_and_cells_are_told_apart(cells, shown, parts):
    [(rich, ordinary)] = rich_message_parts(f"| a | b | c |\n| - | - | - |\n| {' | '.join(cells)} |\n")
    assert _cells(rich) == shown
    plain = [cell.replace("x | y", r"x \| y") for cell in shown]
    assert ordinary == [f"<b>{parts.join('abc')}</b>\n\n{parts.join(plain)}\n\n"]
    assert len(re.sub("<[^>]+>", "", ordinary[0].split("\n\n")[1]).split(parts)) == 3


@pytest.mark.parametrize("row,cells", [
    # A row may omit its last cells: code and formulas in the others stay whole.
    ("| $$P(A|B)$$ | 0.75 |", ["$$P(A|B)$$", "0.75"]), (r"| $$\|x\|$$ | 0.75 |", [r"$$\|x\|$$", "0.75"]),
    ("| $$ P(A|B) $$ | 0.75 |", ["$$ P(A|B) $$", "0.75"]), (r"| \( P(A | B) \) |", [r"\( P(A | B) \)"]),
    ("| `cat f | wc -l` | $$ |", ["<code>cat f | wc -l</code>", "$$"]), ("| $$ | $$$ |", ["$$", "$$$"]),
    ("| a | b |", ["a", "b"]), ("| a |", ["a"]), ("| a | b | c | d |", ["a", "b", "c", "d"]),
    # A sign that pairs with nothing takes no cell of a whole row.
    ("|$$|$$$|x|", ["$$", "$$$", "x"]), ("|$$ low|to $$|x|", ["$$ low", "to $$", "x"]),
    ("| Ctrl+` | Open | `View` |", ["Ctrl+`", "Open", "<code>View</code>"]), ("| don`t | can`t | x |", ["don`t", "can`t", "x"]),
    ("| Backtick (`) | a sign | `x` |", ["Backtick (`)", "a sign", "<code>x</code>"]), (r"| \( | \) | x |", [r"\(", r"\)", "x"]),
    # A short row can need the column boundary back without losing genuine code or formula pipes.
    ("| $$a | b$$ | x |", ["$$a", "b$$", "x"]), ("| $$a (x) | b$$ |", ["$$a (x)", "b$$"]),
    ("|Ctrl+`|Open|`View`|", ["Ctrl+`", "Open", "<code>View</code>"]),
    ("|Ctrl+`|`Open`|x|", ["Ctrl+`", "<code>Open</code>", "x"]),
    ("| $$a | b$$ | x | y |", ["$$a | b$$", "x", "y"]), ("| $$P(A | B)$$ | 0.75 |", ["$$P(A | B)$$", "0.75"]),
    (r"| $$\langle a | b \rangle$$ | 1 |", [r"$$\langle a | b \rangle$$", "1"]),
    ("| $$|x| + |y|$$ | 0.75 |", ["$$|x| + |y|$$", "0.75"]),
    ("| Ctrl+`|` key | x |", ["Ctrl+<code>|</code> key", "x"]),
    ("| abs=`|x|`, `sum` | 5 |", ["abs=<code>|x|</code>, <code>sum</code>", "5"]),
    # Prices give way before code does, and a formula stays when its signs would overfill the row.
    ("| ` cat f | wc -l ` | $$ | $$$ |", ["<code>cat f | wc -l</code>", "$$", "$$$"]),
    ("| x`a|b` | $$ | $$$ |", ["x<code>a|b</code>", "$$", "$$$"]), ("|$|$$|$$$|", ["$", "$$", "$$$"]),
    ("| $$ P(A | B) = 3/4 $$ | 0.75 |", ["$$ P(A | B) = 3/4 $$", "0.75"]),
    (r"|$$ \|x\| $$|0.75|", [r"$$ \|x\| $$", "0.75"]), ("| $$|x|$$ | 0.75 |", ["$$|x|$$", "0.75"]),
])
def test_each_cell_stays_in_its_column_however_many_the_row_has(row, cells):
    [(rich, ordinary)] = rich_message_parts(f"| Metric | Value | Note |\n| - | - | - |\n{row}\n")
    assert _cells(rich) == cells + ["&nbsp;"] * (3 - len(cells))
    head, *_, said = _words("".join(ordinary))
    shown = [cell.strip(" |") for cell in said.split(re.search(r" \|+ ", head)[0])]  # the grid pads a short row
    assert [cell for cell in shown if cell] == [_words(cell)[0] for cell in cells]


@pytest.mark.parametrize("row,cells", [
    ("|Deli|$$|$5|$$$|", ["Deli", "$$", "$5", "$$$"]),
    ("|Deli|$$$$|$5|$$|", ["Deli", "$$$$", "$5", "$$"]),
    ("$$|$5|$$$|Deli", ["$$", "$5", "$$$", "Deli"]),
    (f"|Deli|$$|[stock_list]({_ROW})|$$$|", ["Deli", "$$", "stock_list", "$$$"]),
    (f"| Deli | $$ | [stock_list]({_ROW}) | $$$ |", ["Deli", "$$", "stock_list", "$$$"]),
    (f"|Deli|$$|[stock]({_ROW})|$$$|Extra|", ["Deli", "$$", "stock", "$$$", "Extra"]),
    ("|Deli|$$|x|$$|", ["Deli", "$$|x|$$"]),  # two exact double-dollar fences can delimit real math
    ("|`a|b`|$$|$5|$$$|", ["<code>a|b</code>", "$$", "$5", "$$$"]),
    (f"| $$ | $$$ | [Lunch]({_ROW}) | $$P(A|B)+P(C|D)$$ |", ["$$", "$$$", "Lunch", "$$P(A|B)+P(C|D)$$"]),
    (f"|$$|$$$$|[Lunch]({_ROW})|$$P(A|B)+P(C|D)$$|", ["$$", "$$$$", "Lunch", "$$P(A|B)+P(C|D)$$"]),
    (f"|$$$|[Lunch]({_ROW})|$$|x|$$|", ["$$$", "Lunch", "$$|x|$$"]),
    (f"| $$ | [Lunch]({_ROW}) | $$P(A|B)+P(C|D)$$ | $$$ |", ["$$", "Lunch", "$$P(A|B)+P(C|D)$$", "$$$"]),
    ("|$$|$$P(A|B)$$|$$$|", ["$$", "$$P(A|B)$$", "$$$"]),
    (f"|$$|[Lunch]({_ROW})|$$|x|$$|$$$|", ["$$", "Lunch", "$$|x|$$", "$$$"]),
    (f"| $$ | [Lunch]({_ROW}) | $$ | Deli |", ["$$", "Lunch", "$$", "Deli"]),
    (f"| $$ | $$|x|$$ | [Lunch]({_ROW}) | $$$ |", ["$$", "$$|x|$$", "Lunch", "$$$"]),
    ("|$$|$5|$$|x|$$|$$$|", ["$$", "$5", "$$|x|$$", "$$$"]),
    ("|$$|x|$$|$5|$$|$$$|", ["$$|x|$$", "$5", "$$", "$$$"]),
    (r"|$$|\$x|$$|$$$|", [r"$$|\$x|$$", "$$$"]),
])
def test_price_tier_cells_do_not_become_a_formula_across_columns(row, cells):
    [(rich, ordinary)] = rich_message_parts(f"|Cafe|Breakfast|Lunch|Dinner|\n|-|-|-|-|\n{row}\n")
    assert _cells(rich) == cells + ["&nbsp;"] * (4 - len(cells))
    plain = "".join(ordinary)
    head, *_, said = _words(plain)
    divider = re.search(r" \|+ ", head)[0]
    assert [cell.strip() for cell in said.split(divider)] == [_words(cell)[0] for cell in cells]
    assert _ROW not in rich + plain
