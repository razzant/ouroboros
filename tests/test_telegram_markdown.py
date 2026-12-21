"""Regression tests for markdown_to_telegram_html.

Bug history (v2.1.1): the italic-underscore regex `_(.*?)_` matched across
identifiers like `chat_id` inside `**bold**` spans, producing interleaved
HTML tags (`<b>...<i>...</b>...</i>...`) that Telegram's parser rejects
with HTTP 400 Bad Request. The fix requires non-word context on both
sides of italic/bold underscores so identifiers do not trigger them.

These tests check both behavioural cases (the converter still emits
italic/bold) AND structural well-formedness (XML-style tag nesting),
because the original bug had balanced tag *counts* but broken *order*.
"""

from __future__ import annotations

from xml.etree import ElementTree as ET


from tests.test_telegram_format_parity import _load_skill

# The shared skill loader replaces its package entries in sys.modules.


def _load_converter():
    _plugin, telegram_api = _load_skill()
    return telegram_api.markdown_to_telegram_html


def _assert_well_formed(html: str) -> None:
    """Parse Telegram HTML output as XML to confirm tag nesting is valid."""
    wrapped = f"<root>{html}</root>"
    try:
        ET.fromstring(wrapped)
    except ET.ParseError as exc:
        raise AssertionError(f"Malformed nested HTML: {exc}\n{html}") from exc


def test_identifier_with_underscore_inside_bold_does_not_break_nesting():
    convert = _load_converter()
    # Real-world reproduction from chat: identifiers with underscores inside
    # bold markdown. Two `chat_id` occurrences (one in bold, one outside)
    # used to confuse the italic-underscore regex into wrapping across the
    # bold close tag.
    src = "**авто-захват chat_id**. Запоминаем твой chat_id в state."
    html = convert(src)
    _assert_well_formed(html)
    # chat_id should NOT be wrapped in italic — it's an identifier, not markdown.
    assert "<i>" not in html, f"Spurious italic on identifier: {html}"
    assert "<b>авто-захват chat_id</b>" in html


def test_multiple_identifiers_around_bold_stay_literal():
    convert = _load_converter()
    src = "**OUROBOROS_MODEL** меняется в state_dir/settings.json — owner_chat.json не трогаем."
    html = convert(src)
    _assert_well_formed(html)
    assert "<i>" not in html
    assert "<b>OUROBOROS_MODEL</b>" in html


def test_legitimate_underscore_italic_still_works():
    convert = _load_converter()
    # Underscore italic SHOULD still match when surrounded by whitespace/punctuation.
    src = "This is _italic_ text and **bold** too."
    html = convert(src)
    _assert_well_formed(html)
    assert "<i>italic</i>" in html
    assert "<b>bold</b>" in html


def test_asterisk_italic_unchanged():
    convert = _load_converter()
    src = "*italic-star* and **bold** with chat_id inside."
    html = convert(src)
    _assert_well_formed(html)
    assert "<i>italic-star</i>" in html
    assert "chat_id" in html
    assert "<i>id</i>" not in html  # no spurious italic from `_id`


def test_double_underscore_bold_with_identifier_safe():
    convert = _load_converter()
    src = "__BOLD__ then chat_id afterwards."
    html = convert(src)
    _assert_well_formed(html)
    assert "<b>BOLD</b>" in html
    # `_id` at end-of-word should NOT become italic.
    assert "<i>" not in html


def test_inline_code_with_underscores_untouched():
    convert = _load_converter()
    src = "Use `OUROBOROS_MODEL` and `state_dir/owner_chat.json` here."
    html = convert(src)
    _assert_well_formed(html)
    # Underscores inside code spans must be preserved verbatim.
    assert "<code>OUROBOROS_MODEL</code>" in html
    assert "<code>state_dir/owner_chat.json</code>" in html
    assert "<i>" not in html


def test_bold_with_inline_code_and_identifier():
    convert = _load_converter()
    # The original failure case shape: bold span containing both inline code
    # (with underscores) and a plain identifier with an underscore.
    src = "**Запоминаем `chat_id` в state_dir** — потом подтверждаем."
    html = convert(src)
    _assert_well_formed(html)
    assert "<b>" in html and "</b>" in html
    # Order of opening/closing tags must be valid (the ElementTree parse already verifies that).


def test_tag_balance_and_nesting_on_complex_real_message():
    convert = _load_converter()
    # Long-form sample resembling the actual reply that triggered the 400.
    src = (
        "**Куда хочу прийти**\n\n"
        "Развести на две оси:\n"
        "1. **TELEGRAM_MIRROR_MODE** (select): `tg_replies_only` / `full_mirror`.\n"
        "2. **TELEGRAM_CHAT_ID** — остаётся, но превращается в просто адрес.\n\n"
        "И ещё **авто-захват chat_id**. Первый раз, когда ты пишешь боту, "
        "плагин запоминает твой chat_id в `owner_chat.json` и предлагает в Settings."
    )
    html = convert(src)
    _assert_well_formed(html)
    # No italic tags should have been emitted from identifier underscores.
    assert "<i>" not in html


def test_a_link_to_a_saved_chat_row_reads_as_its_words():
    """``[words](row:<chat>@<ts>#<hex>)`` names a message only the app can open: Telegram shows the words, and every
    other destination, a malformed address included, stays the link it was."""
    convert = _load_converter()
    html = convert("Пост: [полный текст поста](row:7@2025-01-02T03:04:05+00:00#0123456789ab) "
                   "и [сайт](https://example.com).")
    _assert_well_formed(html)
    assert html == 'Пост: полный текст поста и <a href="https://example.com">сайт</a>.'
    assert convert("[**квиз**](row:-5@2026-01-01T00:00:00+00:00#0123456789abcdef)") == "<b>квиз</b>"
    assert convert("[x](row:abc)") == '<a href="row:abc">x</a>'


def test_a_row_link_in_a_table_cell_reads_as_its_words_and_inline_code_keeps_its_text():
    """A table becomes a monospace grid before links are read, so a row link in its cell is read first: the grid shows
    its words, never the address. Inline code shows its literal text, a row link written in it included."""
    convert = _load_converter()
    html = convert("| Result |\n| --- |\n| [report](row:7@2025-01-02T03:04:05+00:00#0123456789ab) |")
    _assert_well_formed(html)
    assert "report" in html and "row:" not in html
    address = "row:7@2025-01-02T03:04:05+00:00#0123456789ab"
    assert convert(f"`[x]({address})`") == f"<code>[x]({address})</code>"
    # A span of several backticks is code too, to the next run of as many: it may hold a backtick, and ends there.
    assert convert(f"``[x]({address})`` and `a` and ``b``") == f"<code>[x]({address})</code> and <code>a</code> and <code>b</code>"
    assert convert(f"`` `[x]({address})` `` shows a link") == f"<code>`[x]({address})`</code> shows a link"
    assert convert(f"``a ` b`` and [y]({address})") == "<code>a ` b</code> and y"


def test_a_row_link_label_is_read_as_markdown_reads_one():
    """A label's brackets pair one level deep, as the app's Markdown reads them, and an escaped bracket or a code span
    in it is its text: the whole label is the link's words, in a paragraph and a table cell alike. An opener left
    unclosed before it stays text; a deeper label is text in the app and here, its address as written."""
    convert = _load_converter()
    address = "row:7@2026-01-01T00:00:00+00:00#0123456789ab"
    assert convert(f"[release [draft]]({address})") == "release [draft]"
    assert convert(f"[a [b [c]] d]({address}) and [e]({address})") == f"[a [b [c]] d]({address}) and e"
    assert convert(f"[a \\] b]({address})") == "a \\] b"
    assert convert(f"[`x]` y]({address})") == "<code>x]</code> y"
    assert convert(f"[a [b]({address})") == "[a b"
    html = convert(f"| Result |\n| --- |\n| [release [draft]]({address}) |")
    _assert_well_formed(html)
    assert "release [draft]" in html and "row:" not in html


def test_a_row_link_reads_as_its_words_in_each_form_the_app_reads_as_one():
    """What the app's Markdown reads as a link to a saved row reads as its words here: with a title, an address in
    angle brackets, a label over a line's end, a link inside a label. A label's own brackets never pair with a later
    link's, and what Markdown reads literally (an escaped opener, a label over a blank line) keeps its address as
    written, never an anchor."""
    convert = _load_converter()
    address = "row:7@2026-01-01T00:00:00+00:00#0123456789ab"
    assert (convert(f"[release [draft]]({address}) and [website](https://example.com)")
            == 'release [draft] and <a href="https://example.com">website</a>')
    assert convert("see [draft] and [website](https://example.com)") == 'see [draft] and <a href="https://example.com">website</a>'
    for target in (f'{address} "title"', f"{address} 'title'", f"{address} (title)", f"<{address}>",
                   f'<{address}> "title"', f"\n{address}\n"):
        assert convert(f"[words]({target})") == "words", target
    assert convert(f"[first line\nsecond line]({address})") == "first line\nsecond line"
    assert convert(f"[a [b]({address}) c]({address})") == "a b c"
    assert convert(f"[see [site](https://x.y) now]({address})") == 'see <a href="https://x.y">site</a> now'
    assert convert(f"[see [row]({address}) now](https://x.y)") == '<a href="https://x.y">see row now</a>'
    for literal in (f"\\[words]({address})", f"[first line\n\nsecond line]({address})"):
        assert convert(literal) == literal, literal


def test_a_row_link_written_as_code_keeps_its_text_where_the_text_is_plain():
    """The helper a plain card calls (``row_link_words``) keeps code as written, as the HTML conversion protects it:
    a link in a fenced block or a code span stays literal, one outside reads as its words, a fence ends any label."""
    _plugin, telegram_api = _load_skill()
    words = telegram_api.row_link_words
    address = "row:7@2026-01-01T00:00:00+00:00#0123456789ab"
    fenced = f"```md\n[the post]({address})\n```"
    assert words(f"{fenced}\nSee [the review]({address}).") == f"{fenced}\nSee the review."
    assert words(f"`[x]({address})` and [y]({address})") == f"`[x]({address})` and y"
    assert words(f"`` `[x]({address})` `` and ``a ` b`` and [y]({address})") == f"`` `[x]({address})` `` and ``a ` b`` and y"
    assert words(f"[a ```\nb]({address})\n```") == f"[a ```\nb]({address})\n```"
    assert telegram_api.markdown_to_telegram_html(fenced) == f"<pre>[the post]({address})\n</pre>"


def test_a_code_span_over_a_line_end_keeps_its_row_link_and_never_swallows_a_fence():
    """A code span the app reads over a line's end keeps a row link in it as written, in the plain text and the HTML
    alike, where its backticks stay text. A fence ends such a span: the block stays a block, never inline code, and
    the links around it read as their words."""
    _plugin, telegram_api = _load_skill()
    words, convert = telegram_api.row_link_words, telegram_api.markdown_to_telegram_html
    address = "row:7@2026-01-01T00:00:00+00:00#0123456789ab"
    spanned = f"`[first\nsecond]({address})` and [y]({address})"
    assert words(spanned) == convert(spanned) == f"`[first\nsecond]({address})` and y"
    assert convert("`start\n```md\nfenced\n```\nend`") == "`start\n<pre>fenced\n</pre>\nend`"
    around = f"`start [a]({address})\n```md\n[b]({address})\n```\n[c]({address}) end`"
    assert words(around) == f"`start a\n```md\n[b]({address})\n```\nc end`"
    html = convert(around)
    _assert_well_formed(html)
    assert html == f"`start a\n<pre>[b]({address})\n</pre>\nc end`"
