"""Static guard: the typography scale holds on the surfaces that adopted it.

The owner's report was "too much small high-contrast white text". Four
independent causes produced it (docs/DESIGN.md):

1. ``class="muted"`` was written at ~50 call sites while the ONLY rule that
   matched it was the scoped ``.marketplace-card-title .muted`` — so muted text
   everywhere else inherited near-white ``--text-primary``;
2. ``.harness-chip`` / ``.reviewer-slot-meta`` declared a size and no colour,
   inheriting the same primary ink;
3. field labels were 12px UPPERCASE at a hand-written ``rgba(255,255,255,.68)``,
   repeated dozens of times per panel;
4. there was no scale at all — every size was a literal px, across three
   mutually inconsistent grey families.

This guard keeps that class closed on every first-party stylesheet. Until the
06.11.2026 convergence it read a delimited "migrated" subset of ``style.css``
(marker pairs in the file); the sheets now carry one system, so there is no
subset to delimit and nothing for a literal to hide behind.

Pattern follows ``tests/test_web_dialogs_static.py``: read the sources, assert
the structural fact, no browser needed.
"""

from __future__ import annotations

import pathlib
from html.parser import HTMLParser
import re


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WEB = REPO_ROOT / "web"

# The four sizes, the three line heights, the two named foregrounds, and the
# four status pairs. The scale is closed: a fifth size token is a design change
# that goes through docs/DESIGN.md, not a stylesheet edit.
TYPE_TOKENS = ("--type-meta", "--type-body", "--type-section", "--type-page")
LINE_TOKENS = ("--line-meta", "--line-body", "--line-title")
FOREGROUND_TOKENS = ("--text-meta", "--text-disabled")
STATUS_TOKENS = (
    "--status-ok-fg", "--status-ok-bg",
    "--status-warn-fg", "--status-warn-bg",
    "--status-error-fg", "--status-error-bg",
    "--status-neutral-fg", "--status-neutral-bg",
)

# Any numeric font-size below the 12px meta floor, in any unit the stylesheets
# actually write: px directly; rem against the 16px root; em against the same
# 16px equivalence (an em resolves against the parent, but a sub-0.75em value
# is sub-meta against every parent size in the four-token scale). Fractions
# (10.5px, 11.5px, 0.7em) count — the old integer-only pattern waved them by.
FONT_SIZE_VALUE = re.compile(r"font-size\s*:\s*(\d+(?:\.\d+)?)(px|rem|em)\b")
TINY_FONT_FLOOR_PX = 12.0


def _is_tiny_font(line: str) -> bool:
    m = FONT_SIZE_VALUE.search(line)
    if not m:
        return False
    value, unit = float(m.group(1)), m.group(2)
    if unit == "px":
        return value < TINY_FONT_FLOOR_PX
    return value * 16.0 < TINY_FONT_FLOOR_PX  # rem/em vs the 12px equivalent


UPPERCASE = re.compile(r"text-transform\s*:\s*uppercase")
# Innermost rule blocks only: the body pattern forbids braces, so an @media
# wrapper cannot match as a selector and the rules nested inside it are matched
# individually. No CSS parser needed for a structural ban.
RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _decommented(css: str) -> str:
    """Blank out ``/* ... */`` while preserving line numbers.

    Comments must go before anything is matched: these stylesheets carry long
    rationale comments that name the very selectors, sizes and rgba() literals
    the rules below them retired, and every one of those mentions would read as
    both a bogus violation and — worse — a bogus selector attached to the next
    real rule."""
    return COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), css)


def _sheet_sources() -> dict[str, str]:
    """Every first-party stylesheet by its repository path with forward slashes on every system (``web/ui.css``),
    comments blanked (vendored sheets are not ours)."""
    return {
        path.relative_to(REPO_ROOT).as_posix(): _decommented(path.read_text(encoding="utf-8"))
        for path in sorted(WEB.glob("*.css"))
    }


# ---------------------------------------------------------------------------
# The scale itself
# ---------------------------------------------------------------------------


def test_type_scale_tokens_are_declared_once_in_the_root_block() -> None:
    css = _decommented(_read("web/ui.css"))
    root = css[: css.index("\n}")]
    assert root.lstrip().startswith(":root"), "expected :root to open web/ui.css"
    for token in TYPE_TOKENS + LINE_TOKENS + FOREGROUND_TOKENS + STATUS_TOKENS:
        assert f"{token}:" in root, f"{token} missing from web/ui.css :root"
    # Exactly four sizes: a fifth --type-* token means the scale grew without a
    # docs/DESIGN.md decision.
    declared = set(re.findall(r"(--type-[a-z]+)\s*:", root))
    assert declared == set(TYPE_TOKENS), (
        "the type scale is closed at four sizes (docs/DESIGN.md 'Type scale'); "
        f"found {sorted(declared)}"
    )


def _root_declarations(rel: str) -> dict[str, str]:
    """The ``:root`` block of a stylesheet as ``{token: value}``.

    The block is the first rule of both files; reading only it keeps a
    component-local ``--foo`` override out of the comparison."""
    css = _decommented(_read(rel))
    root = css[: css.index("\n}")]
    assert root.lstrip().startswith(":root"), f"expected :root to open {rel}"
    return {
        name: " ".join(value.split())
        for name, value in re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", root)
    }


class _Stylesheets(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.paths: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        href = values.get("href") or ""
        # The wizard links the same builtin files under the core-owned /onboarding/static prefix.
        prefix = next((p for p in ("/static/", "/onboarding/static/") if href.startswith(p)), "")
        if tag == "link" and values.get("rel") == "stylesheet" and prefix:
            self.paths.append("web/" + href.removeprefix(prefix).split("?", 1)[0])


def _document_stylesheets(document: str) -> list[str]:
    parser = _Stylesheets()
    parser.feed(_read(document))
    assert parser.paths, f"no local stylesheets in {document}"
    return parser.paths


def test_no_tiny_raw_font_sizes_in_any_sheet() -> None:
    violations: list[str] = []
    for label, source in _sheet_sources().items():
        for lineno, line in enumerate(source.splitlines(), 1):
            if _is_tiny_font(line):
                violations.append(f"{label}:{lineno}: {line.strip()}")
    assert not violations, (
        "Raw sub-12px text is retired: below 12px this dark theme forces a "
        "choice between illegible and glaring, and glaring is what the owner "
        "reported. Use var(--type-meta) (docs/DESIGN.md 'Type scale').\n"
        + "\n".join(violations)
    )


# The small size, as a size declaration (the token or the raw 12px still written in places) or inside a `font`
# shorthand; a block states its leading by a `line-height` or the shorthand's `/`, or is one line by `nowrap`.
SMALL_SIZE = re.compile(r"(?:^|;)\s*font-size\s*:\s*(?:var\(--type-meta(?:\s*,[^()]*)?\)|12px)\s*(?:!important\s*)?(?=;|$)")
FONT_SHORTHAND = re.compile(r"(?:^|;)\s*font\s*:([^;]*)")
SMALL_IN_SHORTHAND = re.compile(r"var\(--type-meta(?:\s*,[^()]*)?\)|(?<![\d.])12px")
LEADING = re.compile(r"(?:^|;)\s*line-height\s*:")
ONE_LINE = re.compile(r"(?:^|;)\s*white-space\s*:\s*nowrap\b")


def _small_text_without_leading(sheets: dict[str, str]) -> list[str]:
    """Every rule block that sets the small size and neither states its leading nor keeps its text on one line. The
    block is what an author reads: a rule whose leading also reaches it from a role on the same element (a `.ui-field`,
    a `.ui-status`) or from its parent still says it, so the reader of the block sees the leading the size takes.
    The size is the token, with or without a fallback, or raw 12px. What it does not see: a later `font` shorthand in
    the same block that resets the leading the block stated before it (the order of declarations is not read)."""
    found = []
    for name, source in sheets.items():
        for match in RULE.finditer(source):
            selector, body = match.groups()
            shorthands = [value for value in FONT_SHORTHAND.findall(body) if SMALL_IN_SHORTHAND.search(value)]
            if not (SMALL_SIZE.search(body) or shorthands):
                continue
            if LEADING.search(body) or any("/" in value for value in shorthands) or ONE_LINE.search(body):
                continue
            line = source.count("\n", 0, match.start() + len(selector) - len(selector.lstrip())) + 1
            found.append(f"{name}:{line}: {' '.join(selector.split())}")
    return found


def test_a_rule_that_sets_the_small_size_states_its_leading() -> None:
    """Small text meant for several lines takes the scale's leading (`--line-meta`, docs/DESIGN.md "Type scale") where
    its rule sets the size: a block that sets the small size states a line height, or keeps its text on one line. A
    one-line control, and small text its context already leads looser, keeps its context's leading by stating
    `inherit`, or states `normal` where a wrapping parent would hand it the scale. The product root carries no leading
    of its own (test_the_product_root_states_no_leading)."""
    assert _small_text_without_leading(_sheet_sources()) == []
    # Both ways, on a sheet of its own: a new small caption without a leading is caught, in either spelling of the size
    # and in a shorthand; a stated leading, a shorthand's leading and a one-line chip are not.
    probe = {"web/probe.css": ".new-caption { color: var(--text-meta); font-size: var(--type-meta); }\n"
                              ".new-note { font-size: 12px; }\n"
                              ".new-label { font: 600 var(--type-meta) var(--font-sans); }\n"
                              "@media (pointer: coarse) { .new-hint { font-size: var(--type-meta); } }\n"
                              ".led { font-size: var(--type-meta); line-height: var(--line-meta); }\n"
                              ".code-tag { font: var(--type-meta)/var(--line-meta) var(--font-mono); }\n"
                              ".chip { font-size: var(--type-meta); white-space: nowrap; }\n"
                              ".body { font-size: var(--type-body); }\n"
                              ".fallback { font-size: var(--type-meta, 12px); }\n"}
    assert _small_text_without_leading(probe) == [
        "web/probe.css:1: .new-caption", "web/probe.css:2: .new-note", "web/probe.css:3: .new-label",
        "web/probe.css:4: .new-hint", "web/probe.css:9: .fallback"]


# A rule whose whole selector is the product's root (`:root`, `html`, `body`, the `.ouro-ui` class on the root), with or
# without its own attributes or states, as opposed to an element under it.
ROOT_COMPOUND = re.compile(r"^(?::root|html|body|\.ouro-ui)(?:[.:\[][^\s>+~]*)*$")


def _root_leading(sheets: dict[str, str]) -> list[str]:
    found = []
    for name, source in sheets.items():
        for match in RULE.finditer(source):
            selector, body = match.groups()
            roots = [each for each in (" ".join(part.split()) for part in _top_level(selector, ",")) if ROOT_COMPOUND.match(each)]
            shorthands = [value for value in FONT_SHORTHAND.findall(body)]
            if roots and (LEADING.search(body) or any("/" in value for value in shorthands)):
                line = source.count("\n", 0, match.start() + len(selector) - len(selector.lstrip())) + 1
                found.append(f"{name}:{line}: {', '.join(roots)}")
    return found


def test_the_product_root_states_no_leading() -> None:
    """The product root carries no leading of its own: one there would lengthen every row and one-line control that
    keeps its context's leading (the Files list's 207 rows by 1.9 px each, every badge, time and sender by 1.19 px)."""
    assert _root_leading(_sheet_sources()) == []
    probe = {"web/probe.css": ".ouro-ui, body { line-height: var(--line-meta); }\n"
                              ":root[data-theme=\"dark\"] { line-height: 1.5; }\n"
                              "html { font: 14px/1.5 var(--font-sans); }\n"
                              "body .row { line-height: 1.5; }\n"
                              "html { font-size: 16px; }\n"}
    assert _root_leading(probe) == [
        "web/probe.css:1: .ouro-ui, body", 'web/probe.css:2: :root[data-theme="dark"]', "web/probe.css:3: html"]


def test_no_uppercase_label_pattern_in_any_sheet() -> None:
    violations: list[str] = []
    for label, source in _sheet_sources().items():
        for selector, body in RULE.findall(source):
            if "label" not in selector.lower():
                continue
            if UPPERCASE.search(body):
                violations.append(f"{label}: {' '.join(selector.split())}")
    assert not violations, (
        "The 12px UPPERCASE label pattern is retired "
        "(docs/DESIGN.md 'Hierarchy rule'): all-caps at a small size costs "
        "legibility, widens every label, and a panel that repeats it dozens of "
        "times makes the labels out-shout the values they describe. Author the "
        "string in sentence case instead of manufacturing caps in CSS.\n"
        + "\n".join(violations)
    )


def test_every_font_weight_is_on_the_published_scale(tmp_path) -> None:
    """The type ladder publishes three weights (docs/DESIGN.md design bible, "Type": 400 to read, 500 for a status word,
    a root's title or a setting's name, 600 for labels, controls and a setting's value): a big figure stays the main
    element by its size, never by an in-between weight (#4375 item 4, owner 27.11.2026). Weights are read exactly as the
    physical report reads the scale (devtools/ui_physical_checks.py), and they carry no recorded debt there."""
    import devtools.ui_physical_checks as checks

    def weights(web: pathlib.Path) -> list[tuple[str, str, list[int]]]:
        literals = checks.scale_literals(checks.first_party_sheets(web), web.parent)
        return sorted((sheet, value, lines) for (sheet, prop, value), lines in literals.items() if prop == "font-weight")

    assert weights(WEB) == [], f"a first-party weight outside 400, 500 and 600: {weights(WEB)}"
    debt = checks.read_debt(checks.DEBT_PATH)
    assert debt is not None and not [key for key in debt if key[1] == "font-weight"], "weights keep no debt"
    specimen = tmp_path / "web"
    specimen.mkdir()
    (specimen / "page.css").write_text(".a { font-weight: 650; }\n.b { font-weight: 600; }\n/* font-weight: 700 */\n"
                                       ".c { font-weight: bold; }\n.d { font-weight: inherit; }\n", encoding="utf-8")
    assert weights(specimen) == [("web/page.css", "650", [1]), ("web/page.css", "bold", [4])]


# ---------------------------------------------------------------------------
# Token hygiene: declared <-> used, in both directions
# ---------------------------------------------------------------------------

# Derive consumers from the real documents; a declaration in the SPA cannot
# accidentally satisfy an unresolved wizard variable (or the reverse).
ROOT_CONSUMERS = tuple(dict.fromkeys(
    _document_stylesheets("web/index.html") + _document_stylesheets("web/onboarding_template.html")
))

VAR_REFERENCE = re.compile(r"var\(\s*(--[a-z0-9-]+)")
DECLARATION = re.compile(r"^\s*(--[a-z0-9-]+)\s*:", re.MULTILINE)


def _js_sources() -> str:
    """Every first-party web script, concatenated: the three page scripts (app.js,
    theme.js and early_looks.js, beside the vendored *.min.js bundles) and the modules.

    JS participates in the variable contract from both ends: it writes measured
    values with ``setProperty('--chat-composer-height', …)`` and it reads themed
    ones with ``getComputedStyle(...).getPropertyValue('--diagram-bg')``. A
    token at either end is live even though no CSS rule mentions it: app.js's
    handles write the dragged box's ``--drag-width``."""
    scripts = [WEB / "app.js", WEB / "theme.js", WEB / "early_looks.js", *sorted((WEB / "modules").rglob("*.js"))]
    return "".join(path.read_text(encoding="utf-8") for path in scripts)


def test_every_css_variable_is_declared_somewhere() -> None:
    """A `var(--typo)` is silent: the declaration simply does not apply and the
    property keeps whatever it inherited. This codebase had six of them —
    `--surface-1`, `--surface-2`, `--danger`, `--warning`, `--mono` and
    `--text-link` — each carrying a hardcoded fallback that was the value
    actually rendering, and three of those fallbacks (`#e5534b`, `#b58900`,
    `#16181d`) were colours from no palette in this product."""
    # Only a JS WRITE declares a variable: `setProperty('--x', …)` or an inline `--x: …` in a
    # style string. A read (`getPropertyValue('--x')`) consumes one, so it must not vouch for it.
    js_written = set(re.findall(r"""setProperty\(\s*['"`](--[\w-]+)|(?<![\w-])(--[a-z][\w-]*)\s*:""", _js_sources()))
    js_written = {name for pair in js_written for name in pair if name}
    dangling: list[str] = []
    for document in ("web/index.html", "web/onboarding_template.html"):
        sheets = _document_stylesheets(document)
        declared = set().union(*(set(DECLARATION.findall(_decommented(_read(rel)))) for rel in sheets))
        for rel in sheets:
            for lineno, line in enumerate(_decommented(_read(rel)).splitlines(), 1):
                for name in VAR_REFERENCE.findall(line):
                    if name not in declared and name not in js_written:
                        dangling.append(f"{document}: {rel}:{lineno}: var({name})")
    assert not dangling, (
        "these variables are never declared, in CSS or by a JS setProperty, so "
        "every rule naming one silently renders its fallback (or nothing). Name "
        "an existing token instead of declaring a new one — the point of the "
        "palette is that it is small (docs/DESIGN.md).\n" + "\n".join(dangling)
    )


def test_every_root_token_has_a_reader() -> None:
    """The other direction, and the one that actually bites. `--tone-ok`,
    `--tone-warn`, `--tone-danger`, `--accent-task/system/user/project` and
    `--ui-tone-*` were named in docs/DESIGN.md as the shared vocabulary and
    referenced by NOTHING — so seven surfaces each invented their own literal
    for the same four states while the file said they were unified. A token
    with no reader is not a reserve; it is a claim the code does not make.

    There is no allowlist. If a token is worth keeping, something uses it."""
    root = _root_declarations("web/ui.css")
    used = set()
    for rel in ROOT_CONSUMERS:
        used |= set(VAR_REFERENCE.findall(_decommented(_read(rel))))
    js = _js_sources()

    orphans = sorted(name for name in root if name not in used and name not in js)
    assert not orphans, (
        "these :root tokens in web/ui.css have no reader in the stylesheets "
        "or the web modules. Either use them or delete them: a documented token "
        "that resolves nowhere is why surfaces reach for literals "
        "(docs/DESIGN.md 'Status and chips').\n"
        + "\n".join(f"  {name}" for name in orphans)
    )


# ---------------------------------------------------------------------------
# The code face: one token for the reader, the editor and Files
# ---------------------------------------------------------------------------

CODE_FACE_SPELLED = re.compile(r"""['"]SF Mono['"]""")


def _code_face_faults(sheets: dict[str, str]) -> list[str]:
    """Each line of ``sheets`` (comments blanked) that spells the code face's stack instead of reading ``--font-mono``,
    whose one declaration in web/ui.css is the only place the stack is written."""
    return [
        f"{label}:{lineno}: {line.strip()}"
        for label, source in sheets.items()
        for lineno, line in enumerate(source.splitlines(), 1)
        if CODE_FACE_SPELLED.search(line) and not re.match(r"\s*--font-mono\s*:", line)
    ]


def test_the_reader_stack_is_one_token_the_reader_and_the_editor_read() -> None:
    """Owner decision 27.11.2026 (#4375 item 3): in reading mode Files shows a file's text as Source does in the chat
    reader (files.js renders the reader's own part), and the editor writes in that face. The stack is one token,
    --font-mono in web/ui.css: no sheet spells it again, and the Files preview gives its content no type of its own
    (its 12px code face in a light grey of its own was a second reader). The two readers as drawn are compared in
    tests/test_ui_smoke_files_project_drafts.py, where a rule scoped to Files or to a theme would show."""
    ui, style = _decommented(_read("web/ui.css")), _decommented(_read("web/style.css"))
    assert len(re.findall(r"^\s*--font-mono\s*:", ui, re.MULTILINE)) == 1, "one --font-mono, in web/ui.css"
    assert "--font-mono" in _root_declarations("web/ui.css")
    for source, selector in ((style, ".document-reader-source"), (ui, ".ui-control-code")):
        assert _declarations(source, selector).get("font-family") == "var(--font-mono)", selector
    preview = _declarations(style, ".files-preview-content")
    typed = sorted(name for name in preview if name.startswith("font") or name in {"color", "line-height", "white-space"})
    assert not typed, ("the preview's text is the reader's own part, not a second recipe", typed)
    assert _code_face_faults(_sheet_sources()) == []
    # Both directions of the reader: a spelled stack fails; the token and its one declaration pass.
    assert _code_face_faults({"web/x.css": ".a { font-family: 'SF Mono', monospace; }"}) == [
        "web/x.css:1: .a { font-family: 'SF Mono', monospace; }"]
    assert _code_face_faults({"web/x.css": ":root {\n    --font-mono: 'SF Mono', monospace;\n}\n.a { font: 12px var(--font-mono); }"}) == []


def test_the_code_face_reaches_the_system_monospace_on_a_mac() -> None:
    """Owner decision 02.12.2026: code reads in the system's monospace face on a Mac. A page cannot reach SF Mono by
    its name, and without a face it can reach a Mac draws the generic monospace, Courier (both engines did), so the
    token names the system face first (SF Mono in WebKit) and Menlo before the cross-platform fallbacks (Chromium on a
    Mac); other systems fall through to their own faces as before."""
    stack = [face.strip().strip("'\"") for face in _root_declarations("web/ui.css")["--font-mono"].split(",")]
    assert stack[0] == "ui-monospace", stack
    assert "Menlo" in stack and stack.index("Menlo") < stack.index("monospace"), stack
    assert stack[-1] == "monospace", stack


# ---------------------------------------------------------------------------
# Focus canon: one ring vocabulary across the whole app (docs/DESIGN.md "Focus")
# ---------------------------------------------------------------------------

FOCUS_FILES = ROOT_CONSUMERS
FOCUS_TOKENS = ("var(--focus-accent-border)", "var(--focus-accent-ring)")


# A selector that only REACTS to another element's keyboard focus paints no focus of its own: the ring is on the
# focused element's own selector, named here beside the exact non-ring declaration it may apply (hiding overlapping
# time/mark content and keeping the drawn Pin's room, or revealing the row's resting-hidden ⋯). No colour, background,
# border or outline may enter.
FOCUS_REACTIONS = {
    "web/style.css: .nav-project-pin:focus-visible ~ .nav-project-row .nav-project-time": (
        "web/style.css: .nav-project-pin:focus-visible", {"visibility": "hidden", "min-inline-size": "var(--pin-room)"},
    ),
    "web/style.css: .nav-project-pin:focus-visible ~ .nav-project-row .nav-mark-slot": (
        "web/style.css: .nav-project-pin:focus-visible", {"visibility": "hidden"},
    ),
    # The keyboard anywhere in a Project row draws its controls (R1, owner 28.11): the item holds the fact for its
    # children, the ⋯ and Pin, the time and mark that give way, and the name's fade (each its direction).
    "web/style.css: .nav-project-item:not(.is-deleting):has(:focus-visible)": (
        "web/style.css: .nav-row:focus-visible", {"--nav-row-controls": "1", "--nav-row-hit": "auto", "--nav-row-end": "hidden",
            "--nav-row-fade": "linear-gradient(to right, var(--edge-curve)), linear-gradient(#000, #000)"},
    ),
    "web/style.css: [dir=\"rtl\"] .nav-project-item:not(.is-deleting):has(:focus-visible)": (
        "web/style.css: .nav-row:focus-visible", {"--nav-row-fade": "linear-gradient(to left, var(--edge-curve)), linear-gradient(#000, #000)"},
    ),
}


def test_every_focus_visible_selector_gets_the_canonical_ring() -> None:
    """Keyboard focus has ONE appearance (docs/DESIGN.md 'Focus'): the
    `--focus-accent-border` outline (or the field idiom's
    `--focus-accent-ring` box-shadow). A `:focus-visible` rule painted in some
    other colour is a second focus vocabulary; a `:focus-visible` selector with
    no ring anywhere is hover paint masquerading as focus.

    The unit is the SELECTOR, not the block: the sanctioned hybrid pattern
    keeps shared hover/focus paint in one rule (no ring) and puts the ring in a
    dedicated `:focus-visible` rule beside it, so a selector passes when ANY of
    its blocks names a focus token. The one kind of exception is a selector that
    reacts to another element's focus (`FOCUS_REACTIONS`): it passes only while
    the focused element's own selector is ringed, its declarations match its
    pinned non-ring visibility/reveal change, and an entry no sheet holds any
    more fails."""
    per_selector: dict[str, list[bool]] = {}
    for rel in FOCUS_FILES:
        source = _decommented(_read(rel))
        for selector_list, body in RULE.findall(source):
            has_token = any(token in body for token in FOCUS_TOKENS)
            for selector in selector_list.split(","):
                selector = " ".join(selector.split())
                if ":focus-visible" not in selector:
                    continue
                per_selector.setdefault(f"{rel}: {selector}", []).append(has_token)
    assert per_selector, "no :focus-visible rules found; is the parse broken?"
    stale = sorted(set(FOCUS_REACTIONS) - set(per_selector))
    assert not stale, f"FOCUS_REACTIONS names selectors no sheet holds: {stale}"
    for reaction, (ringed, allowed_paint) in FOCUS_REACTIONS.items():
        rel, selector = reaction.split(": ", 1)
        paint = _declarations(_decommented(_read(rel)), selector)
        assert paint == allowed_paint, f"a focus reaction must only apply its pinned non-ring change: {reaction}: {paint}"
        assert any(per_selector.get(ringed, [])), f"the element {reaction!r} reacts to has no ring of its own: {ringed}"
    unringed = sorted(
        selector for selector, hits in per_selector.items()
        if not any(hits) and selector not in FOCUS_REACTIONS
    )
    assert not unringed, (
        "these :focus-visible selectors never name var(--focus-accent-border) "
        "or var(--focus-accent-ring) in any of their rule blocks, so keyboard "
        "focus there is either invisible or a second colour vocabulary "
        "(docs/DESIGN.md 'Focus'):\n" + "\n".join(f"  {s}" for s in unringed)
    )


# The chosen sidebar row is the solid crimson, where the room's focus ring and unread crimson vanish; it restates both
# tokens as the fill's ink (one vocabulary: the ring still reads --focus-accent-border, the mark --mark-unread).
CHOSEN_ROW_INKS = {"--focus-accent-border": "var(--tone-crimson-ink)", "--mark-unread": "var(--tone-crimson-ink)"}


def _specificity(selector: str) -> tuple[int, int, int]:
    ids = len(re.findall(r"#[\w-]+", selector))
    classes = len(re.findall(r"\.[\w-]+|\[[^\]]*\]", selector))
    pseudo = len(re.findall(r"(?<!:):(?!:|not\(|is\(|where\(|has\()[\w-]+", selector))
    return ids, classes + pseudo, 0


def test_the_chosen_sidebar_row_rings_and_marks_in_its_fills_ink() -> None:
    """On `.nav-row.active` (solid `--tone-crimson`) the focus ring and an unread mark take `--tone-crimson-ink`, and
    no rule restates them so for a row that is not chosen. The restatement outranks the card's dark-voice one (it
    restates the same two tokens for `.nav-ouro`), so the chosen card reads the fill's ink too."""
    source = _decommented(_read("web/style.css"))
    chosen: list[tuple[int, str]] = []
    unchosen: list[str] = []
    card_voice: list[tuple[int, str]] = []
    for match in RULE.finditer(source):
        selector_list, body = match.group(1), match.group(2)
        decls = {name: value.strip() for name, value in re.findall(r"(--[\w-]+)\s*:\s*([^;]+)", body)}
        inks = any(decls.get(name) == value for name, value in CHOSEN_ROW_INKS.items())
        for selector in (" ".join(s.split()) for s in selector_list.split(",")):
            if selector.endswith(".nav-ouro") and decls.get("--focus-accent-border"):
                card_voice.append((match.start(), selector))
            if not inks or not re.search(r"\.nav-(row|ouro|project)", selector):
                continue
            if selector.endswith(".nav-row.active") and all(
                    decls.get(name) == value for name, value in CHOSEN_ROW_INKS.items()):
                chosen.append((match.start(), selector))
            elif ".active" not in selector:
                unchosen.append(selector)
    assert chosen, "no rule restates the chosen sidebar row's focus ring and unread mark as --tone-crimson-ink"
    assert not unchosen, f"a row that is not chosen takes the chosen fill's ink for its ring and mark: {unchosen}"
    assert card_voice, "the card's dark voice no longer restates the focus token; re-read this witness"
    position, selector = chosen[-1]
    for card_position, card_selector in card_voice:
        assert (_specificity(selector), position) > (_specificity(card_selector), card_position), (
            f"{selector!r} does not outrank {card_selector!r}, so the chosen card keeps the voice's ring")


# The chosen Project row's Pin and ⋯ stand on its fill as the row's siblings (the Pin before it, the ⋯ after it), so the
# row's own restatement does not reach them: each selector names the control as its subject beside the chosen row.
CHOSEN_ROW_CONTROLS = {
    ".nav-project-pin": r"\.nav-project-pin:has\(\+ \.nav-project-row\.active\)$",
    ".nav-project-kebab": r"\.nav-project-row\.active ~ \.nav-project-kebab$",
}


def _subject(selector: str) -> str:
    """A selector's last compound, the arguments of its :has()/:is()/:not() left out."""
    flat = re.sub(r"\((?:[^()]|\([^()]*\))*\)", "()", selector)
    return re.split(r"\s*[\s>+~]\s*", flat.strip())[-1]


def test_the_chosen_rows_pin_and_menu_ring_in_its_fills_ink() -> None:
    """The Pin and the ⋯ of the chosen Project row lie on its solid crimson outside `.nav-row.active`, where the room's
    ring reads 1.14:1 in the light theme and 2.02:1 in the dark one: they restate `--focus-accent-border` as
    `--tone-crimson-ink`, as the chosen row does for its own ring, and the Pin and the ⋯ of a row that is not chosen
    keep the room's ring."""
    source = _decommented(_read("web/style.css"))
    ringed: dict[str, list[str]] = {control: [] for control in CHOSEN_ROW_CONTROLS}
    unchosen: list[str] = []
    for selector_list, body in RULE.findall(source):
        decls = {name: value.strip() for name, value in re.findall(r"(--[\w-]+)\s*:\s*([^;]+)", body)}
        if decls.get("--focus-accent-border") != CHOSEN_ROW_INKS["--focus-accent-border"]:
            continue
        for selector in (" ".join(s.split()) for s in selector_list.split(",")):
            for control, chosen in CHOSEN_ROW_CONTROLS.items():
                if control in _subject(selector):
                    (ringed[control] if re.search(chosen, selector) else unchosen).append(selector)
    missing = sorted(control for control, selectors in ringed.items() if not selectors)
    assert not missing, f"the chosen row's {missing} keep the room's ring on its crimson fill"
    assert not unchosen, f"a Pin or a ⋯ that is not the chosen row's takes the fill's ink for its ring: {unchosen}"


def _declarations(source: str, selector: str) -> dict[str, str]:
    """Every declaration a sheet gives this exact selector, a later rule over an earlier one."""
    found: dict[str, str] = {}
    for selector_list, body in RULE.findall(source):
        if selector in (" ".join(s.split()) for s in selector_list.split(",")):
            found.update((name, value.strip()) for name, value in re.findall(r"([\w-]+)\s*:\s*([^;]+)", body))
    return found


def _top_level(text: str, separators: str) -> list[str]:
    """``text`` cut at each separator that stands outside parentheses (a selector list at its commas, a selector at
    its combinators), the pieces stripped and the empty ones left out."""
    pieces, depth, start = [], 0, 0
    for at, char in enumerate(text):
        depth += (char == "(") - (char == ")")
        if depth == 0 and char in separators:
            pieces.append(text[start:at])
            start = at + 1
    return [piece.strip() for piece in pieces + [text[start:]] if piece.strip()]


# The voice's full colour on Ouroboros's card: its token, or the card's restatement of it (in the dark theme the card
# token is the voice's own colour).
LOUD_VOICE = re.compile(r"var\(--voice-ouroboros(?:-card)?\)")
NOT_ARGUMENT = re.compile(r":not\((?:[^()]|\([^()]*\))*\)")


def _loud_cards(source: str) -> list[str]:
    """The selectors that paint Ouroboros's card in the voice's full colour (a background or the card's named fill)
    where the card itself is not asked to be chosen: its compound names the card and no .active outside a :not()."""
    loud = []
    for selector_list, body in RULE.findall(source):
        if not any(LOUD_VOICE.search(value) for name, value in re.findall(r"([\w-]+)\s*:\s*([^;]+)", body)
                   if name.startswith("background") or name == "--nav-ouro-fill"):
            continue
        for selector in (" ".join(each.split()) for each in _top_level(selector_list, ",")):
            card = NOT_ARGUMENT.sub("", _top_level(selector, " >+~")[-1])
            if re.search(r"\.nav-ouro(?![\w-])", card) and not re.search(r"\.active(?![\w-])", card):
                loud.append(selector)
    return loud


def test_mains_card_is_chosen_only_where_main_is_and_rests_in_its_note_tint() -> None:
    """One chosen place in the sidebar (owner 27.11.2026): Main's card takes the strong crimson only while Main is where
    you are, and everywhere else (a Project, a section in front) rests in its voice's calm note tint, which a hover
    deepens one step. The card names its fill once, so its picture's dot is ringed in whatever it shows; no rule paints
    a card that is not chosen in the voice's full colour."""
    source = _decommented(_read("web/style.css"))
    fill = lambda selector: _declarations(source, selector).get("--nav-ouro-fill")  # noqa: E731
    assert fill(".nav-ouro") == "var(--voice-ouroboros-note)"
    assert fill(":root .nav-ouro.active") == "var(--tone-crimson)"
    hover = _declarations(source, ".nav-ouro:not(.active):hover")
    assert hover.get("--nav-ouro-fill") == "var(--voice-ouroboros-note-hover)"
    assert hover.get("background") == "var(--nav-ouro-fill)"
    assert _declarations(source, ".nav-ouro-ava > .nav-ava-mark").get("box-shadow") == "0 0 0 2px var(--nav-ouro-fill)"
    loud = _loud_cards(source)
    assert not loud, f"a card that is not chosen is painted in the voice's full colour: {loud}"
    # Both ways, on sheets of their own: a resting card in the voice's colour is caught, a :not(.active) included and
    # the card token too; the chosen card's own fill and another element's paint are not.
    assert _loud_cards(".nav-ouro:not(.active) { background: var(--voice-ouroboros); }") == [".nav-ouro:not(.active)"]
    hovered = "@media (hover: hover) { .x, .nav-row.nav-ouro:hover { --nav-ouro-fill: var(--voice-ouroboros-card) } }"
    assert _loud_cards(hovered) == [".nav-row.nav-ouro:hover"]
    assert _loud_cards(":root .nav-ouro.active { --nav-ouro-fill: var(--voice-ouroboros); }") == []
    assert _loud_cards(".nav-ouro-text, .nav-ouro .nav-ouro-ava { background: var(--voice-ouroboros); }") == []


def _rules(source: str):
    """(selector, its declarations) for each innermost rule of a sheet, each selector of a list on its own."""
    for selector_list, body in RULE.findall(source):
        declarations = {name.lower(): value.strip() for name, value in re.findall(r"([\w-]+)\s*:\s*([^;]+)", body)}
        for selector in (" ".join(each.split()) for each in _top_level(selector_list, ",")):
            yield selector, declarations


def _has(compound: str, name: str) -> bool:
    return bool(re.search(rf"\.{name}(?![\w-])", compound))


def _faint_notes_and_examples(sheets: dict[str, str]) -> list[str]:
    """Where a progress note or a field's example reads faint: a placeholder not in the meta ink at full strength (a
    deliberately empty one, transparent, aside), a progress note given an opacity, its words an ink other than the
    meta ink, or its sender an ink of the note's own instead of its role's."""
    found = []
    for name, source in sheets.items():
        for selector, said in _rules(source):
            compounds = _top_level(NOT_ARGUMENT.sub("", selector), " >+~")
            subject = compounds[-1]
            if subject.endswith("::placeholder") and said.get("color") != "transparent" and (
                    said.get("color") != "var(--text-meta)" or said.get("opacity") != "1"):
                found.append(f"{name}: {selector} reads color {said.get('color')}, opacity {said.get('opacity')}")
            if not any(_has(each, "chat-bubble") and _has(each, "progress") for each in compounds):
                continue
            if _has(subject, "chat-bubble") and _has(subject, "progress") and said.get("opacity", "1") != "1":
                found.append(f"{name}: {selector} fades the whole note ({said['opacity']})")
            if _has(subject, "sender") and "color" in said:
                found.append(f"{name}: {selector} gives the sender the note's own ink ({said['color']})")
            if _has(subject, "message") and said.get("color", "var(--text-meta)") != "var(--text-meta)":
                found.append(f"{name}: {selector} writes the note's words in {said['color']}")
    return found


def test_progress_notes_and_field_examples_read_in_the_meta_ink() -> None:
    """Readable progress notes and placeholders (owner 27.11.2026): a progress note is quiet by its size and the meta
    ink, never faded as a whole; its sender keeps its role's ink; a field's example (the shared field, the composers,
    Settings search, the model picker, a question's comment, setup) is the meta ink at full strength in every engine,
    where it was the disabled ink, a muted ink or Firefox's own fade. The no-limit field's example is deliberately
    empty (its No limit says it) and stays transparent."""
    sheets = _sheet_sources()
    assert _faint_notes_and_examples(sheets) == []
    words = [said.get("color") for source in sheets.values() for selector, said in _rules(source)
             if (parts := _top_level(selector, " >+~")) and _has(parts[-1], "message")
             and any(_has(each, "chat-bubble") and _has(each, "progress") for each in parts)]
    assert "var(--text-meta)" in words, words
    assert any(said == {"color": "var(--text-meta)", "opacity": "1"} for selector, said in _rules(sheets["web/ui.css"])
               if selector.endswith("::placeholder") and _has(selector, "ui-control")), "the shared field's example"
    # Both ways, on sheets of their own: each faint form is caught; the empty example and a note that is not one
    # are not.
    faint = {"a.css": ".chat-bubble.progress { opacity: 0.72; }"
                      " .chat-bubble.progress .sender { color: var(--assistant-sender); }"
                      " .chat-bubble.progress > .message { color: var(--text-secondary); }"
                      " .settings-search > input::placeholder { color: var(--text-disabled); }"
                      " .ui-control::placeholder { color: var(--text-meta); }"}
    assert len(_faint_notes_and_examples(faint)) == 5, _faint_notes_and_examples(faint)
    quiet = {"b.css": ".costs-limits .ui-control::placeholder { color: transparent; }"
                      " .chat-bubble:not(.progress) { opacity: 0.5; }"
                      " .chat-bubble.progress .message { color: var(--text-meta); }"}
    assert _faint_notes_and_examples(quiet) == []


def test_the_cards_quiet_label_keeps_its_words_in_a_narrow_sidebar() -> None:
    """Main Chat moves below the name in a narrow card; a wide card keeps the existing single row. How it keeps one
    line wherever it stands, and what Main is doing takes its place on a narrow card (C1), is measured where it is
    drawn: tests/test_status_marks_nav_browser.py holds the card's height at every width, count, language and theme."""
    source = _decommented(_read("web/style.css"))
    narrow = re.search(r"@container ourocard \(max-width: 200px\)\s*\{(.*?)\n\}", source, re.S)
    assert narrow, "the card needs its own container rule at the narrow sidebar widths"
    assert _declarations(source, ".nav-ouro-text").get("container") == "ourocard / inline-size"
    wide = source[:narrow.start()] + source[narrow.end():]
    label = _declarations(wide, ".nav-ouro-line1 > .nav-row-label")
    assert "height" not in label and "--label-line" not in label, "no one-line clipping trap"
    assert not _declarations(source, ".nav-ouro-line1 > .nav-row-label::before"), "no spacer that hides the room name"
    assert "order" not in label and "flex-basis" not in label, "wide cards keep the label beside the name"
    small = narrow.group(1)
    assert _declarations(small, ".nav-ouro-line1").get("flex-wrap") == "wrap"
    name = _declarations(small, ".nav-ouro-name")
    assert name.get("flex") == "1 1 0" and name.get("min-width") == "0", "a wide name yields to the count and mark"
    assert {key: name.get(key) for key in ("overflow", "white-space", "text-overflow")} == {
        "overflow": "hidden", "white-space": "nowrap", "text-overflow": "ellipsis"}, name
    assert _declarations(source, ".nav-ouro-line1 > .nav-mark-slot").get("flex") == "0 0 18px"
    label = _declarations(small, ".nav-ouro-line1 > .nav-row-label")
    assert {key: label.get(key) for key in ("order", "flex-basis")} == {"order": "4", "flex-basis": "100%"}, label


# ---------------------------------------------------------------------------
# Horizontal overflow: the red scrollbar on Settings -> Advanced
# ---------------------------------------------------------------------------


def test_every_mask_keeps_its_webkit_companion() -> None:
    """Mask and composition keep their prefixed declarations for older WebKit views."""
    for path in ("web/ui.css", "web/style.css"):
        for selector, body in RULE.findall(_decommented(_read(path))):
            for prop in ("mask-image", "mask-composite"):
                if re.search(rf"(?<![-\w]){prop}\s*:", body):
                    assert f"-webkit-{prop}" in body, (path, selector.strip(), prop)
