"""Static guards for the appearance pass: the facts a browser cannot show.

Three of the four claims here are invisible to the Playwright suite:

* ``private_mode=False`` decides whether the DESKTOP shell keeps localStorage
  across a full quit-and-reopen. The browser tests drive a browser, and a server
  restart never reproduced the loss — only closing the app did. This source guard verifies the flag, not
  actual retention: the rebuilt desktop launcher still needs a cold-launch test.
* a colour baked into a ``data:`` URI cannot be themed, because a CSS custom
  property cannot be interpolated into the URI string. The fix is to make the
  whole image a token, or to cut the shape with a black SVG mask out of a token
  background; either is a structural fact about the stylesheet.
* the appearance choice is client-local. ``web/modules/settings.js`` collects
  ``input[id^="s-"]`` into the ``/api/settings`` payload, so the guarantee
  "Appearance never writes runtime settings" rests on the panel owning no such
  input. The browser suite asserts the consequence; this asserts the cause.

Pattern follows ``tests/test_web_dialogs_static.py``: read the sources, assert
the structural fact, no browser needed.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WEB = REPO_ROOT / "web"

# Every first-party window must explicitly request persistent storage.
WEBVIEW_HOSTS = {"launcher.py": 2, "ouroboros/launcher_onboarding.py": 2, "ouroboros/launcher_startup_failure.py": 2}


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _assert_persistent_webview_starts(source: str, rel: str) -> int:
    calls = [node for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and isinstance(node.func.value, ast.Name)
             and node.func.value.id == "webview" and node.func.attr == "start"]
    for call in calls:
        assert any(keyword.arg == "private_mode" and isinstance(keyword.value, ast.Constant)
                   and keyword.value.value is False for keyword in call.keywords), (
            f"{rel}:{call.lineno}: webview.start() must explicitly pass private_mode=False; "
            "a private WebView discards the appearance choice when the window closes"
        )
    return len(calls)


def test_every_first_party_window_uses_a_persistent_profile():
    from ouroboros.launcher_background import PERSISTENT_WEBVIEW_STORAGE

    # Check the claim made by shell_info as well as the literal flag on all six native loop doors.
    assert PERSISTENT_WEBVIEW_STORAGE is True
    assert {rel: _assert_persistent_webview_starts(_read(rel), rel) for rel in WEBVIEW_HOSTS} == WEBVIEW_HOSTS


def test_persistent_profile_guard_reads_multiline_calls_and_ignores_non_calls():
    source = '''
# webview.start()
example = "webview.start(private_mode=True)"
other.start(private_mode=True)
webview.start(
    debug=False,
    private_mode=False,
    menu=build_menu(),
)
'''
    assert _assert_persistent_webview_starts(source, "fixture.py") == 1


@pytest.mark.parametrize("argument", ["", "private_mode=True", "private_mode=0"])
def test_persistent_profile_guard_rejects_missing_or_non_false_argument(argument):
    with pytest.raises(AssertionError, match="must explicitly pass private_mode=False"):
        _assert_persistent_webview_starts(f"webview.start(\n    {argument}\n)", "fixture.py")


_MASK_DECLARATION = re.compile(r"^\s*(?:-webkit-)?mask(?:-image)?\s*:")
_SVG_INK = re.compile(r"(?:fill|stroke|stop-color|flood-color|color)\s*[=:]\s*['\"]?([^'\";)\s]+)", re.I)
# A mask only cuts the shape out of the element's own token paint (`background: var(--…)`); its geometry
# is drawn black, and any other ink would be a tone baked into the mask (a luminance mask reads it).
_GEOMETRY_INKS = {"none", "black", "%23000", "%23000000"}


_TOKEN_DECLARATION = re.compile(r"(--[\w-]+)\s*:\s*url\(\"data:image/svg\+xml")
_TOKEN_USE = re.compile(r"([\w-]+)\s*:[^;{}]*var\((--[\w-]+)\)")
_MASK_PROPERTY = re.compile(r"(?:-webkit-)?mask(?:-image)?")


def _mask_only_tokens(css: str) -> set[str]:
    """Custom properties holding SVG geometry that the sheet only ever uses as a mask (the shared `--ui-caret`)."""
    uses: dict[str, set[str]] = {}
    for prop, token in _TOKEN_USE.findall(css):
        uses.setdefault(token, set()).add(prop)
    return {token for token, props in uses.items() if all(_MASK_PROPERTY.fullmatch(prop) for prop in props)}


def _baked_svg_lines(css: str) -> list[str]:
    """Inline SVG lines that fix a colour: neither the `--select-arrow` token nor black mask geometry, the latter
    written on a mask itself or held by a token the sheet uses only as a mask."""
    masks = _mask_only_tokens(css)

    def geometry(line: str) -> bool:
        uncoloured = {ink.lower() for ink in _SVG_INK.findall(line)} <= _GEOMETRY_INKS
        token = _TOKEN_DECLARATION.search(line)
        return uncoloured and bool(_MASK_DECLARATION.match(line) or (token and token.group(1) in masks))

    return [line for line in css.splitlines() if "data:image/svg+xml" in line and "--select-arrow:" not in line
            and not geometry(line)]


def test_the_select_arrow_is_a_theme_token_not_a_baked_colour():
    ui = _read("web/ui.css")
    dark, light = ui.split(':root[data-theme="light"]', 1)
    assert "--select-arrow:" in dark and "--select-arrow:" in light
    # Two DIFFERENT inks: the pale arrow on a white field was the reported defect. The arrow is the set's filled
    # chevron, so its visible ink is its fill (a stroked arrow would carry it as its stroke).
    ink = r"--select-arrow:.*?(?:fill|stroke)='(%23[0-9a-fA-F]{6})'"
    dark_ink, light_ink = re.search(ink, dark).group(1), re.search(ink, light).group(1)
    assert dark_ink.lower() != light_ink.lower()
    for rel in ("web/ui.css", "web/settings.css", "web/style.css", "web/onboarding.css"):
        baked = _baked_svg_lines(_read(rel))
        assert not baked, f"{rel}: inline SVG carries a fixed colour: {baked}"


_SVG = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg'%3E%3Cpath d='M5 7.5 10 12.5' fill='none' stroke='{}'/%3E%3C/svg%3E\")"


@pytest.mark.parametrize(("line", "baked"), [
    (f"    --select-arrow: {_SVG.format('%23efeff2')};", False),
    (f"    mask-image: {_SVG.format('black')};", False),
    (f"    -webkit-mask-image: {_SVG.format('black')};", False),
    (f"    background-image: {_SVG.format('black')};", True),
    (f"    mask-image: {_SVG.format('black').replace('/%3E', ' style=%22fill:%23888%22/%3E')};", True),
    # A geometry token is a mask only where the sheet uses it as one; unused or painted as a background it is baked,
    # and a tone inside it is baked wherever it is used.
    (f":root {{ --caret: {_SVG.format('black')}; }}\n.x {{ mask: var(--caret) center / contain no-repeat; }}", False),
    (f":root {{ --caret: {_SVG.format('black')}; }}", True),
    (f":root {{ --caret: {_SVG.format('black')}; }}\n.x {{ mask: var(--caret); background-image: var(--caret); }}", True),
    (f":root {{ --caret: {_SVG.format('%23888')}; }}\n.x {{ mask: var(--caret); }}", True),
])
def test_inline_svg_guard_separates_token_paint_and_mask_geometry_from_baked_colour(line, baked):
    assert bool(_baked_svg_lines(line)) is baked


def _rules(css: str) -> list[tuple[str, str]]:
    """``(selector, body)`` of every innermost rule, comments removed (an @media wrapper is not a selector)."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return [(" ".join(selector.split()), body) for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)]
def test_status_text_uses_foreground_roles_not_raw_hues():
    # Raw hues remain valid for fills/borders, never small status text.
    for rel in ('web/style.css', 'web/settings.css'):
        assert not re.search(r'(?:^|[;{])\s*color:\s*var\(--(?:amber|red|green|blue)\)',
                             _read(rel), re.M), rel


def test_surface_sheets_carry_no_near_white_ink():
    """Light is only as complete as the last hard-coded near-white literal.

    `rgba(250, 250, 250, .1)` is a border on the Dark shell and nothing at all on the Light one;
    near-white text is simply unreadable there. Such ink goes through the palette channels
    (`rgba(var(--neutral-rgb), a)`) or a foreground role; only `web/ui.css`, the token sheet,
    may name a literal, because it declares both palettes side by side.
    """
    near_white = re.compile(r"rgba\(\s*(2[0-5]\d)\s*,\s*(2[0-5]\d)\s*,\s*(2[0-5]\d)\s*,")
    leftovers = [
        f"{sheet.relative_to(REPO_ROOT)}:{number}: {line.strip()}"
        for sheet in sorted(WEB.glob("*.css")) if sheet.name != "ui.css"
        for number, line in enumerate(sheet.read_text(encoding="utf-8").splitlines(), 1)
        if near_white.search(line)
    ]
    assert not leftovers, "near-white literals outside the token sheet:\n" + "\n".join(leftovers)


def _resolved(value: str, palette: dict, seen: tuple = ()) -> str:
    """``value`` with each ``var(--name)`` in it replaced by that name's value in ``palette``, through any chain of
    aliases, spacing normalised as ``_palette_values`` does; a name the palette does not hold stays ``var(--name)``."""
    def one(found):
        name = found.group(1)
        return found.group(0) if name in seen or name not in palette else _resolved(palette[name], palette, seen + (name,))
    return re.sub(r"(?<![\d])\.(\d)", r"0.\1", re.sub(r"\s+", "", re.sub(r"var\((--[\w-]+)\)", one, value)))


def _plate_faults(css: str, part: str = ".ui-icon-button::before") -> list[str]:
    """Each plate the part's rules paint, resolved through its aliases in each theme, that draws nothing (a name no
    theme holds, transparent, the shorthand's reset `none` or a CSS-wide keyword, which leave the button's own empty
    background) or is the paint of the objects it lies on (the float and object surfaces), so the round button it draws
    is not there."""
    plates = [plate.strip() for selector, body in _rules(css) if selector == part
              for plate in re.findall(r"(?:^|[;\s])background(?:-color)?\s*:\s*([^;]+)", body)]
    if not plates:
        return [f"{part} has no plate"]
    dark = _palette_values(css, ":root")
    themes = {"dark": dark, "light": {**dark, **_palette_values(css, ':root[data-theme="light"]')}}
    faults = []
    for plate in plates:
        for theme, palette in themes.items():
            paint = _resolved(plate, palette)
            if "var(" in paint or paint in {"transparent", "none", "initial", "unset", "inherit", "revert", "revert-layer"}:
                faults.append(f"{theme}: {plate} draws no plate")
            faults += [f"{theme}: {plate} is {paint}, as {surface} is" for surface in ("--surface-float", "--surface-object")
                       if paint == _resolved(palette[surface], palette)]
    return faults


def test_a_round_icon_buttons_plate_reads_on_its_object_in_both_themes():
    """A staged file's × is a round button inside the staged capsule (owner's choice of 27.11.2026, #4374 item 7); a
    plate in the capsule surface is the capsule's own white in the light theme. Every plate the part paints counts, each
    resolved through its aliases in each theme; the specimens are that plate, the chip alias that is the same white in
    the light theme, a later rule that repaints the plate, a name no theme holds, a transparent plate and a later
    shorthand reset of it (`background: none`, as the button itself writes)."""
    ui = _read("web/ui.css")
    assert _plate_faults(ui) == []
    plate = lambda paint: re.sub(r"(\.ui-icon-button::before\s*\{[^}]*?background(?:-color)?\s*:\s*)[^;]+",  # noqa: E731
                                 lambda found: found.group(1) + paint, ui, count=1)
    white = lambda name: [f"light: var({name}) is #ffffff, as --surface-float is",  # noqa: E731
                          f"light: var({name}) is #ffffff, as --surface-object is"]
    assert _plate_faults(plate("var(--surface-capsule)")) == white("--surface-capsule")
    assert _plate_faults(plate("var(--chip-float)")) == white("--chip-float")
    assert _plate_faults(ui + "\n.ui-icon-button::before { background-color: var(--surface-capsule); }") == white("--surface-capsule")
    assert _plate_faults(plate("var(--tone-quiet-hvoer)")) == [f"{theme}: var(--tone-quiet-hvoer) draws no plate"
                                                               for theme in ("dark", "light")]
    assert _plate_faults(plate("transparent")) == [f"{theme}: transparent draws no plate" for theme in ("dark", "light")]
    assert _plate_faults(ui + "\n.ui-icon-button::before { background: none; }") == [f"{theme}: none draws no plate"
                                                                                     for theme in ("dark", "light")]


# ---- Screens before the interface (#1111): what paints before, or outside, the page that reads the choice ----

def _constant(rel: str, name: str) -> str:
    """A module-level string constant, read without importing its module (a skill's sidecar among them)."""
    for node in ast.parse(_read(rel)).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return node.value.value
    raise LookupError(f"{rel}: {name}")


def _palette_values(css: str, selector: str) -> dict:
    """``--name: value`` of one rule as the stylesheet writes it, ``var(--neutral-rgb)`` and spacing normalised."""
    body = "".join(found for sel, found in _rules(css) if sel == selector)
    values = dict(re.findall(r"(--[\w-]+)\s*:\s*([^;]+)", body))
    neutral = values.get("--neutral-rgb", "")
    clean = lambda value: re.sub(r"(?<![\d])\.(\d)", r"0.\1", re.sub(r"\s+", "", value.replace("var(--neutral-rgb)", neutral)))  # noqa: E731
    return {name: clean(value) for name, value in values.items()}


def test_on_dark_a_sections_open_page_is_where_you_are_and_every_other_choice_stays_soft():
    """DESIGN principle 4: the open page of a section wears the strong crimson of the chosen chat on dark and the soft one
    on light; a tab, a filter, a segment and a setting's choice are the soft one in both."""
    ui, settings = _read("web/ui.css"), _read("web/settings.css")
    page = ('.section-shell:is([data-section-view="page"], [data-section-view="auto"]) '
            '.section-row:is([aria-current="page"], [aria-selected="true"])')
    others = [(ui, ".app-tab.active, .app-tab.is-active"), (ui, ".filter-chip.active"), (ui, '.ui-segment:is(.active, [aria-checked="true"])'),
              (settings, '.settings-choice:is([aria-checked="true"], [aria-pressed="true"])')]
    dark = _palette_values(ui, ":root")
    for theme, palette in (("dark", dark), ("light", {**dark, **_palette_values(ui, ':root[data-theme="light"]')})):
        def pair(css, selector):
            body = next(found for name, found in _rules(css) if name == selector)
            return tuple(_resolved(re.search(rf"(?:^|[;\s]){prop}\s*:\s*([^;]+)", body).group(1), palette)
                         for prop in ("background", "color"))
        soft = (palette["--tone-crimson-soft"], palette["--tone-crimson-soft-ink"])
        assert pair(ui, page) == ((palette["--tone-crimson"], palette["--tone-crimson-ink"]) if theme == "dark" else soft), theme
        assert {pair(css, selector) for css, selector in others} == {soft}, theme


def test_a_dark_rooms_neutral_heights_are_three_clear_greys_and_lights_object_stays_white():
    """DESIGN principle 2: the object's veil over the room and the tray's over that object give the approved greys, and the
    object's opaque copy (a chart's halo, a dot's ring) is that very grey. Light keeps its white object and pale tray."""
    ui = _read("web/ui.css")
    dark, light = _palette_values(ui, ":root"), _palette_values(ui, ':root[data-theme="light"]')

    def over(veil, under):
        *top, alpha = (float(part) for part in veil[len("rgba("):-1].split(","))
        return "#" + bytes(round(a * alpha + b * (1 - alpha)) for a, b in zip(top, bytes.fromhex(under[1:]))).hex()

    room = dark["--bg-primary"]
    card = over(dark["--surface-object"], room)
    assert [room, card, over(dark["--surface-tray"], card)] == ["#0f0f11", "#1f1f23", "#2b2b30"]
    assert dark["--surface-object-opaque"] == card
    assert (light["--surface-object"], light["--surface-tray"]) == ("#ffffff", "rgba(32,35,43,0.03)")


def test_screens_before_the_interface_restate_exactly_the_palette():
    """The macOS window's first frame and the Telegram connecting page paint before ui.css can load, in code
    that cannot read it; they restate the palette's own room and ink, both themes."""
    from ouroboros.launcher_window_chrome import ROOM

    ui = _read("web/ui.css")
    dark, light = _palette_values(ui, ":root"), _palette_values(ui, ':root[data-theme="light"]')
    assert ROOM == {"light": light["--bg-primary"], "dark": dark["--bg-primary"]}
    page = _constant("skills/telegram/scripts/sidecar.py", "_BOOTSTRAP_HTML")
    css = re.search(r"<style>(.*?)</style>", page, re.S).group(1)
    for theme, selector, palette in (("dark", "html", dark), ("light", 'html[data-theme="light"]', light)):
        restated = _palette_values(css, selector)
        assert restated["--bg-primary"] == palette["--bg-primary"], theme
        assert restated["--text-secondary"] == palette["--text-secondary"], theme


def test_a_host_charts_default_series_are_the_approved_tokens_of_each_theme():
    """#474, owner 27.10: four series in one order for both themes, deeper in Light. theme_palette.js keeps
    the dark values as the colours of a config built without a document and of a page without the tokens."""
    ui = _read("web/ui.css")
    names = [f"--chart-series-{n}" for n in range(1, 5)]
    dark, light = _palette_values(ui, ":root"), _palette_values(ui, ':root[data-theme="light"]')
    assert [light[name] for name in names] == ["#c0284c", "#2c68d0", "#1e9c76", "#bd6a00"]
    assert [dark[name] for name in names] == ["#ee6780", "#60a5fa", "#3fdca3", "#fbbf24"]
    fallback = re.search(r"CHART_SERIES = Object\.freeze\(\[([^\]]*)\]\)", _read("web/modules/theme_palette.js"))
    assert re.findall(r"'(#[0-9a-f]{6})'", fallback.group(1)) == [dark[name] for name in names]


def test_windows_before_the_server_wear_the_interface_not_a_fixed_palette():
    """Every launcher window whose page is a string is built by ``standalone_page.window_page`` (theme.js and
    ui.css inlined) and opens in the room colour of macOS (``paint_room``); no colour is written into those pages.
    The terminal setup notice's HTML is checked at ``create_window`` in ``test_onboarding_host``."""
    def calls(tree, name):
        return [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and (getattr(node.func, "attr", None) or getattr(node.func, "id", None)) == name]

    launch, onboarding, failure = [ast.parse(_read(rel)) for rel in WEBVIEW_HOSTS]
    for tree, renderer, count in ((launch, "_window_page", 1), (onboarding, "window_page", 1),
                                  (failure, "window_page", 2)):
        assert sum(any(arg.arg == "html" for arg in call.keywords) for call in calls(tree, "create_window")) == count
        assert len(calls(tree, renderer)) == count

    # Wizard and two-404 notice both take the one painter in their window loop helper.
    show = next(node for node in ast.walk(onboarding) if isinstance(node, ast.FunctionDef) and node.name == "show")
    assert {call.args[0].id for call in calls(onboarding, "show")} == {"create_wizard", "create_notice"}
    assert len(calls(show, "paint_room")) == 1
    # Both standalone presenters receive the launcher's pre-main paint hook; a headless Git notice needs none.
    [git] = [call for call in calls(launch, "show_git_required") if call.keywords]
    [startup_failed] = calls(launch, "show")
    for hook in (next(arg.value for arg in git.keywords if arg.arg == "attach"), startup_failed.args[1]):
        assert calls(hook, "attach_setup") and calls(hook, "paint_room")
    for name in ("show_git_required", "show"):
        presenter = next(node for node in ast.walk(failure) if isinstance(node, ast.FunctionDef) and node.name == name)
        assert len(calls(presenter, "attach")) == 1
    source = _read("launcher.py")
    window_css = _constant("ouroboros/standalone_page.py", "_WINDOW_CSS")
    assert not re.search(r"#[0-9a-fA-F]{3,6}\b", window_css)
    assert "background:#0f0f11" not in source and "color:#efeff2" not in source
