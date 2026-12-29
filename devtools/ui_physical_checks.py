"""Advisory checks of physical facts on the finished screen (docs/DESIGN.md "How to build a screen").

The owner's decision of 27.11.2026 (#4383, mechanism 1): a few cheap checks that measure what can be measured and
judge nothing. Each answers ``clean``, ``warn`` or ``not_run`` with its reason and the facts it saw, and the exit code
is 0 whatever they find: the report sits beside review and never gates a commit. Where a page cannot be drawn (no
Playwright, no browser, no page given) the two checks of the drawn screen say ``not_run`` and why, never ``clean``.

1. ``top_band_line``: the visible controls of a page's top band stand on one line. A band's controls are every control
   its header holds (in the macOS window the sidebar's first row too), by structure, so a control that left the line is
   measured, never dropped. In the macOS window the line is the one the window reports (the shell's
   ``--window-chrome-mid``), lower only where the row has no room for its controls (a large Interface size, a narrow
   window: the row starts at the window's top and holds its tallest control); a shell that reports no centre, a
   browser and a phone compare each band's controls with its leading control. In Telegram's fullscreen a room's bar
   stands on Telegram's row, and so do the drawer picture and the one action a section's header keeps there; what that
   layout puts under the row (a narrow row's action, rails, other actions) is counted and said, not compared with the
   row. A centre more than one device pixel off is reported with the control, its box and the delta; the reported
   centre stays beside each band's line. A band with one control and no line to stand on compares nothing; a page that
   does not open makes the walk incomplete (``not_run`` unless something already stands off); a page no sidebar row
   opens (Extensions, behind a Settings door) is named as not walked, and an open Project panel or a page's inner
   levels are not opened. The window-chrome browser tests keep their own guarantee for Main and Find a project; this
   walks every page the sidebar offers, at each viewport given.
2. ``scale``: box shadows, corner radii, font weights, spacing, and the blur and shadows of filters in the first-party
   sheets come from the scale: a token (or a calc of tokens), zero, a percentage or a length relative to the window, a
   keyword, and the weights 400, 500 and 600. A value written through ``var()`` is taken as the scale: the custom
   property's own definition is not followed, and the report says so. Today's literals outside it are the recorded
   debt (``ui_scale_debt.json``: per sheet, property and value, how many declarations carry it). The debt only
   shrinks: a literal beyond the record warns with its places; a record larger than the sheets is reported, to be
   rewritten with ``--write-debt`` (which is also how a literal someone accepts enters it: never by itself). With no
   sheet to read the check is ``not_run`` and ``--write-debt`` refuses, leaving the record as it is. Type sizes, the
   edge's curve, and the floating objects' named material have their own tests and are not read here.
3. ``floating_cover``: what lies on the controls of the pages the line check walks (DESIGN §10 "Layers and dismissal": a
   menu or sheet may cover what lies under it while it owns the interaction; a notice or a floating command leaves other
   available controls reachable). The layers are the product's: a notice is a toast stack's (a stack cut to scroll
   takes the pointer itself and counts whole), a floating command a control standing on the float shadow (DESIGN
   principle 4), a menu or a sheet a popup, dialog or the room's search sheet that floats by itself, is carried alone by
   its nearest out-of-flow box (a dialog in its backdrop, whose scrim takes its own presses) or is modal. A control is
   available when it is shown, enabled, takes the pointer and lies in no inert, hidden or transparent box; an input that
   shows nothing of its own (transparent or without size, as a switch's checkbox over its track) is pressed on a label
   of it that shows, since a press there operates it. A box counts by the part of it that shows, inside the window and
   every box whose overflow cuts it, at that box's edges as drawn, a scale included (up to a fixed box; a row scrolled
   wholly out of its feed is not shown). A layer lies on a control where a press at one of nine points across the
   overlap of those parts lands on the layer and, under the box the layer floats in, on the control. A notice or a
   floating command lying on a control that a press reaches at none of the nine points read across it (a sampling
   limit: nine points, not every pixel) leaves it unreachable and warns, with both, their boxes, the overlap and the
   points it takes; one over part of a control a press still reaches is a fact beside the result, with that reach, and
   reads clean. What a menu or a sheet lies over is counted beside it, never warned and its reach not read (a frame
   cannot tell how long it owns the interaction). Counts are of overlaps, a layer's with a control. A walk that met none
   of these layers measured nothing (``not_run``), and a page that does not open leaves it incomplete, as it does the
   line's; so does a page whose cover read fails, named with its error, while its line stays measured.

    python devtools/ui_physical_checks.py [--url http://127.0.0.1:8765] [--engine chromium|webkit]
        [--viewport 1280x860 --viewport 390x844] [--window-chrome TOP,START[,MID]] [--out report.json]
        [--web DIR] [--debt FILE] [--write-debt]

``--window-chrome`` writes what the macOS shell writes (its band's height, the lights' far edge and their centre, in
CSS px) into a page served without the shell; the numbers come from a real window. ``measure_pages`` takes a page a
caller has already opened (a stand over frozen data, a test's fixture) and measures every page the sidebar opens for the
line and for what covers what; ``judge_band`` and ``judge_cover`` turn such measurements into their results, and
``report(band, web, debt_path, cover=...)`` sets the three side by side (without ``cover`` that check says it was not
measured by this caller).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Any, Iterable

REPO = pathlib.Path(__file__).resolve().parents[1]
WEB = REPO / "web"
DEBT_PATH = pathlib.Path(__file__).with_name("ui_scale_debt.json")
CLEAN, WARN, NOT_RUN = "clean", "warn", "not_run"


def result(check: str, status: str, reason: str, observations: Iterable[dict] = ()) -> dict:
    return {"check": check, "status": status, "reason": reason, "observations": list(observations)}


# ---- 2. the scale ----------------------------------------------------------------------------------------------------

# A declaration starts a rule's body or follows another one: a feature query's condition is not one.
_DECLARATION = re.compile(r"(?<=[{;}])\s*(box-shadow|border(?:-[a-z]+)*-radius|font-weight|padding(?:-[a-z]+)*"
                          r"|margin(?:-[a-z]+)*|gap|row-gap|column-gap|(?:-webkit-)?(?:backdrop-)?filter)\s*:\s*([^;{}]+)")
_VAR = re.compile(r"var\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)")
# Absolute and font-relative lengths; a length relative to the window or a container counts as a percentage does.
_LENGTH = re.compile(r"(?<![\w.#-])(-?(?:\d+\.?\d*|\.\d+))(?:px|rem|em|ex|ch|rlh|lh|cap|ic|pt|pc|cm|mm|in|q)\b")
_WEIGHTS = {"400", "500", "600", "normal", "inherit", "initial", "unset", "revert"}


def _value(raw: str) -> str:
    return re.sub(r"\s*!important$", "", " ".join(raw.split()))


def off_scale(prop: str, value: str) -> bool:
    """Whether a declared value carries a literal outside the scale: a fact of the sheet, never a judgment of it."""
    value = _value(value)
    if prop == "font-weight":
        return value not in _WEIGHTS and not value.startswith("var(")
    return any(float(number) != 0 for number in _LENGTH.findall(_VAR.sub("", value)))


def first_party_sheets(web: pathlib.Path = WEB) -> list[pathlib.Path]:
    return sorted(path for path in web.rglob("*.css") if "vendor" not in path.relative_to(web).parts)


def scale_literals(sheets: Iterable[pathlib.Path], root: pathlib.Path) -> dict[tuple[str, str, str], list[int]]:
    """Every off-scale literal of the sheets: (sheet, property, value) -> the lines that declare it."""
    found: dict[tuple[str, str, str], list[int]] = {}
    for path in sheets:
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"/\*.*?\*/", lambda comment: re.sub(r"[^\n]", " ", comment.group()), text, flags=re.S)
        sheet = path.relative_to(root).as_posix()
        for match in _DECLARATION.finditer(text):
            prop, value = match.group(1), _value(match.group(2))
            if off_scale(prop, value):
                found.setdefault((sheet, prop, value), []).append(text.count("\n", 0, match.start(1)) + 1)
    return found


def read_debt(path: pathlib.Path) -> Counter | None:
    """The recorded debt, or None when there is no readable list (then the check is not_run, never clean)."""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))["entries"]
        return Counter({(sheet, prop, value): int(count) for sheet, prop, value, count in rows})
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_debt(path: pathlib.Path, literals: dict[tuple[str, str, str], list[int]]) -> int:
    """One entry a line, sorted, so a change of the debt reads as the lines it adds or drops."""
    entries = [[sheet, prop, value, len(lines)] for (sheet, prop, value), lines in sorted(literals.items())]
    about = ("Box shadows, blur, radii, font weights and spacing declared outside the scale in the first-party sheets, as "
             "devtools/ui_physical_checks.py found them: [sheet, property, value, declarations]. The list only "
             "shrinks; rewrite it with --write-debt when a literal leaves or an accepted one enters.")
    rows = ",\n  ".join(json.dumps(entry, ensure_ascii=False) for entry in entries)
    path.write_text(f'{{\n "about": {json.dumps(about)},\n "entries": [\n  {rows}\n ]\n}}\n', encoding="utf-8")
    return len(entries)


def check_scale(web: pathlib.Path = WEB, debt_path: pathlib.Path = DEBT_PATH) -> dict:
    sheets = first_party_sheets(web)
    if not sheets:
        return result("scale", NOT_RUN, f"no first-party style sheet under {web}: nothing was read")
    debt = read_debt(debt_path)
    if debt is None:
        return result("scale", NOT_RUN, f"no readable debt list at {debt_path}: record today's with --write-debt")
    literals = scale_literals(sheets, web.parent)
    now = Counter({key: len(lines) for key, lines in literals.items()})
    grown = [{"sheet": sheet, "property": prop, "value": value, "lines": literals[(sheet, prop, value)],
              "recorded": debt[(sheet, prop, value)], "now": now[(sheet, prop, value)]}
             for sheet, prop, value in sorted(now) if now[(sheet, prop, value)] > debt[(sheet, prop, value)]]
    shrunk = [{"sheet": sheet, "property": prop, "value": value, "recorded": debt[(sheet, prop, value)],
               "now": now[(sheet, prop, value)], "shrunk": True}
              for sheet, prop, value in sorted(debt) if now[(sheet, prop, value)] < debt[(sheet, prop, value)]]
    note = f"; the record is larger than the sheets in {len(shrunk)} place(s): rewrite it with --write-debt" if shrunk else ""
    read = f"; {len(sheets)} sheet(s) read, a value through var() taken as the scale without following its definition"
    if grown:
        return result("scale", WARN, f"{len(grown)} literal(s) outside the scale beyond the recorded debt{note}{read}", grown + shrunk)
    return result("scale", CLEAN, f"no literal outside the scale beyond the recorded debt{note}{read}", shrunk)


# ---- 1. the top band's line --------------------------------------------------------------------------------------------

# One page as drawn, read-only: what its line comes from (the macOS window's reported centre and the row it keeps,
# Telegram's row in its fullscreen), then each band (a page header; in the macOS window the sidebar's first row, Find a
# project and +) with every visible control it holds. Controls belong to a band by structure, never by where they
# stand, so one that left the line is still measured. An input inside its label is the label's box, the capsule the
# person sees. The sidebar's row says when the product keeps it off the window's row: the head scrolls with its list
# (a short window), or Find a project starts under the lights (they keep their row, the field wraps under it). A
# section's header in Telegram's fullscreen shares Telegram's row with its drawer picture (the leading slot) and the
# one action the layout pins there; a narrow row puts that action under it, with the rails and other actions
# (DESIGN "Telegram"): those are counted, not of the band.
BAND_JS = r"""() => {
  const root = document.documentElement, integrated = root.dataset.windowChrome === 'integrated';
  const round = (v) => Math.round(v * 100) / 100;
  const length = (value, host = root) => {
    const probe = document.createElement('div');
    probe.style.cssText = `position:absolute;visibility:hidden;pointer-events:none;height:${value}`;
    host.append(probe);
    const height = probe.getBoundingClientRect().height;
    probe.remove();
    return round(height);
  };
  const shown = (n) => {
    if (!n.getClientRects().length || n.closest('[hidden], [inert], [aria-hidden="true"]')) return false;
    const b = n.getBoundingClientRect(), s = getComputedStyle(n);
    return b.width > 0 && b.height > 0 && s.visibility !== 'hidden' && b.bottom > 0 && b.top < innerHeight
      && b.right > 0 && b.left < innerWidth;
  };
  const CONTROLS = 'button, a[href], input:not([type="hidden"]), select, summary, [role="button"], [role="tab"], [role="switch"]';
  const name = (n) => (n.getAttribute('aria-label') || n.getAttribute('title') || n.textContent || n.getAttribute('placeholder')
    || n.tagName.toLowerCase()).trim().replace(/\s+/g, ' ').slice(0, 60);
  const mid = parseFloat(getComputedStyle(root).getPropertyValue('--window-chrome-mid'));
  const fullscreen = root.dataset.telegramFullscreen === 'active';
  const bands = [...document.querySelectorAll('.page.active .page-header')].filter(shown).map((node) => {
    const room = node.matches('.chat-page-header, .project-panel-bar');
    const section = fullscreen && !room && node.matches('#content > .page > .app-page-header');
    return [node, room ? 'room bar' : 'page header', '', section ? { top: length('var(--telegram-row-top, 0px)', node) } : null];
  });
  const sidebar = document.getElementById('primary-sidebar'), head = sidebar?.querySelector('.sidebar-head > .nav-projects-header');
  if (integrated && head && shown(head)) {
    const find = head.querySelector('.nav-projects-find');
    bands.push([head, 'sidebar head', sidebar.hasAttribute('data-bars-crowd') ? 'crowd'
      : find && root.dataset.layout !== 'stack' && root.getAttribute('dir') !== 'rtl'
        && find.getBoundingClientRect().left < length('var(--window-chrome-start, 0px)') ? 'wrapped' : '', null]);
  }
  const telegram = fullscreen && root.dataset.layout === 'stack';
  return { devicePx: round(1 / (window.devicePixelRatio || 1)),
    window: integrated ? { mid: Number.isFinite(mid) ? mid : null, row: length('var(--window-chrome-row, 0px)') } : null,
    telegram: telegram ? { top: length('var(--tg-row-top, 0px)'), height: length('var(--tg-row-h, 0px)') } : null,
    bands: bands.map(([node, band, own, row]) => {
      const all = [...node.querySelectorAll(CONTROLS)].filter(shown).filter((n) => !n.parentElement.closest(CONTROLS));
      const kept = row ? all.filter((n) => node.contains(n.closest('.app-page-leading')) || getComputedStyle(n).position === 'absolute') : all;
      return { band, own, ...(row ? { telegram_row: row, below: all.length - kept.length } : {}), controls: kept.map((n) => {
        const label = n.matches('input, select') ? n.closest('label') : null;
        const b = (label && node.contains(label) ? label : n).getBoundingClientRect();
        return { control: name(n), box: [b.left, b.top, b.width, b.height].map(round) };
      }) };
    }) };
}"""

# Settled: the fonts loaded and every finite animation done (live work's dots loop forever), then two frames for the
# layout after them; a page that never settles is measured after the transport's own bound.
SETTLE_JS = """() => Promise.race([document.fonts.ready.then(() => Promise.all(document.getAnimations()
        .filter((a) => a.effect && a.effect.getTiming().iterations !== Infinity).map((a) => a.finished.catch(() => null))))
    .then(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))),
    new Promise((done) => setTimeout(done, 5000))])"""


PLACES_JS = "() => [...new Set([...document.querySelectorAll('[data-nav-page]')].map((n) => n.dataset.navPage))]"
UNWALKED_JS = "(walked) => [...document.querySelectorAll(':is(#content, #place-window) > .page[id^=\"page-\"]')].map((n) => n.id.slice(5)).filter((id) => !walked.includes(id))"


def measure_pages(page: Any, viewport: str) -> list[dict]:
    """Every page the sidebar offers, opened by its row in an already drawn UI, as BAND_JS and COVER_JS read it; a page
    no row opens (a place behind another's door) is listed as not walked."""
    measured = []
    places = page.evaluate(PLACES_JS)
    for place in places:
        page.evaluate("id => document.querySelector(`[data-nav-page=\"${id}\"]`).click()", place)
        try:
            page.wait_for_selector(f"#page-{place}.active", timeout=15_000)
        except Exception as exc:  # a page that does not show is a fact of the run, not of the line
            reason = f"{type(exc).__name__}: {(str(exc).splitlines() or [''])[0][:160]}"
            measured.append({"page": place, "viewport": viewport, "bands": [], "missing": reason})
            continue
        page.evaluate(SETTLE_JS)
        view = {"page": place, "viewport": viewport, **page.evaluate(BAND_JS)}
        try:  # read apart from the line: a failure here leaves that view's cover unmeasured and its line as it was read
            view.update(page.evaluate(COVER_JS))
        except Exception as exc:
            view["cover_error"] = f"{type(exc).__name__}: {(str(exc).splitlines() or [''])[0][:160]}"
        measured.append(view)
    return measured + [{"page": place, "viewport": viewport, "bands": [], "not_walked": "no sidebar row opens it"}
                       for place in page.evaluate(UNWALKED_JS, places)]


OFF_ROW = {"crowd": "the leading control: the column's head scrolls with its list in a short window",
           "wrapped": "the leading control: Find a project wrapped under the lights, which keep their row"}


def band_line(view: dict, band: dict) -> tuple[float | None, str]:
    """Where a band's controls stand (CSS px from the page's top) and where that line comes from; None when a band
    without a line to stand on holds one control, which nothing can be compared with. The macOS window's line is the
    lights' centre, lowered only where the row has no room for its controls: a row starts at the window's top and is
    never shorter than its tallest control nor than the row the window keeps (``--window-chrome-row``). Telegram's
    fullscreen row holds a room's bar the same way; a section's header keeps its drawer picture and its pinned action
    on that row, at the row's top under the status bar. Elsewhere, and where the window reports no centre (an older
    shell), the band's controls stand on its leading control's line."""
    controls, window, telegram = band["controls"], view.get("window"), view.get("telegram")
    tallest = max(control["box"][3] for control in controls)
    if window and window.get("mid") is not None and not band.get("own"):
        line = max(window["mid"], window["row"] / 2, tallest / 2)
        return line, ("the window: --window-chrome-mid" if line == window["mid"]
                      else f"the window's row, as tall as its controls need: the lights' centre {window['mid']} lies higher")
    if telegram and band["band"] == "room bar":
        return telegram["top"] + max(telegram["height"], tallest) / 2, "Telegram's row under the status bar"
    if band.get("telegram_row"):
        return band["telegram_row"]["top"] + tallest / 2, "Telegram's row: the controls a section keeps on it"
    if len(controls) < 2:
        return None, ""
    first = controls[0]["box"]
    source = OFF_ROW.get(band.get("own") or "") or (
        "the leading control: the window reports no centre" if window else "the leading control: no window line")
    return first[1] + first[3] / 2, source


def judge_band(measured: list[dict] | None, unavailable: str = "") -> dict:
    """The line check from measurements: a centre more than one device pixel off its band's line warns. Every band
    measured is in the observations with its line and where the line comes from (a page's line beside another page's
    is a fact for the reader, not a verdict here); a control off its line follows with its box and delta. What was not
    measured is said: a band with nothing to compare, a page that did not open (the check is then incomplete, not_run,
    unless something already stands off), a page no row opens."""
    if unavailable:
        return result("top_band_line", NOT_RUN, unavailable)
    views = measured or []
    seen, off, alone = [], [], []
    for view in views:
        for band in view.get("bands", []):
            where = {"page": view["page"], "viewport": view["viewport"], "band": band["band"]}
            line, source = band_line(view, band) if band["controls"] else (None, "")
            if line is None:
                alone.append({**where, "controls": len(band["controls"]), "compared": "nothing to compare"})
                continue
            row = {**where, "source": source, "line": round(line, 2)}
            seen.append({**row, "controls": len(band["controls"]), **({"window": view["window"]["mid"]} if view.get("window") else {}),
                         **({"below": band["below"]} if band.get("below") else {})})
            for control in band["controls"]:
                delta = round(control["box"][1] + control["box"][3] / 2 - line, 2)
                if abs(delta) > view["devicePx"]:
                    off.append({**row, "control": control["control"], "box": control["box"], "delta": delta, "off": True})
    missing = [{"page": v["page"], "viewport": v["viewport"], "missing": v["missing"]} for v in views if v.get("missing")]
    unwalked = [{"page": v["page"], "viewport": v["viewport"], "not_walked": v["not_walked"]} for v in views if v.get("not_walked")]
    walked = (f"{sum(row['controls'] for row in seen)} control(s) in {len(seen)} band(s) on "
              f"{len({(row['page'], row['viewport']) for row in seen})} page view(s)")
    below = sum(band.get("below", 0) for view in views for band in view.get("bands", []))
    notes = "".join(f"; {note}" for note in (
        below and f"{below} control(s) the layout keeps under Telegram's row are not of the band",
        alone and f"{len(alone)} band(s) without a line to stand on hold fewer than two controls: nothing to compare",
        missing and f"{len(missing)} page view(s) did not open",
        unwalked and f"not walked: {', '.join(sorted({row['page'] for row in unwalked}))} (no sidebar row opens it)") if note)
    facts = off + seen + alone + missing + unwalked
    if off:
        return result("top_band_line", WARN, f"{len(off)} of {walked} stand off their band's line{notes}", facts)
    if not seen:
        return result("top_band_line", NOT_RUN, f"no band with a line to measure on the pages walked{notes}", facts)
    if missing:
        return result("top_band_line", NOT_RUN, f"incomplete: {walked} stand on their band's line{notes}", facts)
    return result("top_band_line", CLEAN, f"{walked} stand on their band's line{notes}", facts)


def chrome_script(spec: tuple[float, ...]) -> str:
    """The attributes the macOS shell writes (launcher_window_chrome.py), for a page served without it."""
    top, start, *mid = spec
    props = [("--window-chrome-top", top), ("--window-chrome-start", start)] + ([("--window-chrome-mid", mid[0])] if mid else [])
    sets = "".join(f"r.style.setProperty('{name}', '{value}px');" for name, value in props)
    return ("(() => { const set = () => { const r = document.documentElement; r.dataset.windowChrome = 'integrated';"
            f"{sets} }}; if (document.documentElement) set(); else new MutationObserver((_, o) => {{"
            " if (document.documentElement) { o.disconnect(); set(); } }).observe(document, { childList: true }); })();")


def draw(url: str, engine: str = "chromium", viewports: Iterable[tuple[int, int]] = ((1280, 860), (390, 844)),
         window_chrome: tuple[float, ...] | None = None) -> tuple[list[dict], str]:
    """Every page the sidebar offers at each viewport, drawn and measured; ([], why) when nothing could be drawn."""
    if not url:
        return [], "no page to draw: give --url of a running Ouroboros UI"
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        return [], f"Playwright is not installed here ({exc})"
    measured: list[dict] = []
    try:
        # This standalone script can open live widgets. Read the core's guard without importing the app.
        quiet = (REPO / "ouroboros/tools/browser_quiet.js").read_text(encoding="utf-8").strip()
        if not quiet:
            raise RuntimeError("Empty browser_quiet.js")
        with sync_playwright() as pw:
            args = ["--disable-audio-output", "--mute-audio"] if engine == "chromium" else None
            browser = getattr(pw, engine).launch(headless=True, args=args)
            try:
                for width, height in viewports:
                    context = browser.new_context(viewport={"width": width, "height": height})
                    context.add_init_script(f"{quiet}({json.dumps(engine)})")
                    page = context.new_page()
                    if window_chrome:
                        page.add_init_script(chrome_script(window_chrome))
                    page.goto(url, wait_until="domcontentloaded", timeout=60_000)
                    page.wait_for_selector("[data-nav-page]", timeout=60_000)
                    measured += measure_pages(page, f"{width}x{height} {engine}")
                    context.close()
            finally:
                browser.close()
    except Exception as exc:  # no browser, no server, a closed target: the screen was not drawn, so nothing is known
        return [], f"the page could not be drawn: {type(exc).__name__}: {(str(exc).splitlines() or [''])[0][:200]}"
    return measured, ""


# ---- 3. what covers what -----------------------------------------------------------------------------------------------

# One page as drawn, read-only but for a moment's probe of the float shadow: the available controls (shown, enabled, in
# no inert, hidden or transparent box; a control inside another is its outer one; an input that shows nothing of its
# own, as a switch's transparent checkbox, pressed on its label that shows), then every layer of the four kinds
# DESIGN §10 names, each with the controls it lies on. A notice is a toast stack's, unless its stack takes the pointer
# itself (cut to scroll: toast.js, style.css), when the stack counts whole; a floating command stands on the float shadow
# (DESIGN principle 4: ↓ latest, Back to reading, a photo's •••); a menu or a sheet is a popup, dialog or the room's
# search sheet (chat_search.js) that floats by itself, is carried alone by its nearest out-of-flow box (every box between
# holds nothing else: a dialog in its backdrop) or is modal (aria-modal, an open modal dialog), a nested one belonging to
# its outer one. A layer lies on a control at a point where the press lands on the layer and the first box under the one
# the layer floats in is the control's: a notice's or a floating command's is itself, or the positioned box around it
# that has its own size (a •••'s details); a carried menu's or sheet's is its carrier, so its backdrop's scrim, which
# takes its own presses, is not what it lies on. Every box counts by the part of it that shows (the window and each box
# whose overflow cuts it, at its edges as drawn, up to a fixed box); nine points across the overlap of those parts are
# read, and for a notice or a floating command nine across the control's part say where a press still reaches it.
COVER_JS = r"""() => {
  const round = (v) => Math.round(v * 100) / 100, style = (n) => getComputedStyle(n);
  const CONTROLS = 'button, a[href], input:not([type="hidden"]), select, textarea, summary, [contenteditable="true"], '
    + '[role="button"], [role="link"], [role="tab"], [role="switch"], [role="checkbox"], [role="radio"], [role="option"], '
    + '[role^="menuitem"]';
  const LAYERS = '[role="menu"], [role="listbox"], [role="dialog"], dialog, .ui-popup, .chat-find';
  const named = (ids) => (ids || '').split(/\s+/).map((id) => document.getElementById(id)?.textContent || '').join(' ').trim();
  const name = (n) => (n.getAttribute('aria-label') || named(n.getAttribute('aria-labelledby')) || n.getAttribute('title')
    || n.textContent || n.getAttribute('placeholder') || n.tagName.toLowerCase()).trim().replace(/\s+/g, ' ').slice(0, 60);
  const out = (n) => ['absolute', 'fixed'].includes(style(n).position);
  const clear = (n) => style(n).visibility !== 'hidden' && !n.closest('[hidden], [inert], [aria-hidden="true"]');
  const opaque = (n) => { for (let at = n; at; at = at.parentElement) if (style(at).opacity === '0') return false; return true; };
  // The box whose overflow can cut n: its parent, or for an absolute box its containing block (a static box between
  // does not cut it); the page's own boxes are the window's.
  const holder = (n) => {
    let up = n.parentElement;
    if (style(n).position === 'absolute') while (up && style(up).position === 'static') up = up.parentElement;
    return up === document.body || up === document.documentElement ? null : up;
  };
  const seen = (n) => {  // the part of its box the window and every box that cuts it show, or null where nothing shows
    const b = n.getBoundingClientRect();
    let r = [Math.max(b.left, 0), Math.max(b.top, 0), Math.min(b.right, innerWidth), Math.min(b.bottom, innerHeight)];
    for (let at = n, up; style(at).position !== 'fixed' && (up = holder(at)); at = up) {  // up to a fixed box
      const s = style(up), c = up.getBoundingClientRect();
      if (['inline', 'contents'].includes(s.display)) continue;  // overflow cuts only a box that holds its content
      // Its client box is in its own layout units: drawn with a scale (a lifted card), it is scaled as its box is drawn.
      const sx = c.width / up.offsetWidth || 1, sy = c.height / up.offsetHeight || 1;
      const x = c.left + up.clientLeft * sx, y = c.top + up.clientTop * sy;
      if (s.overflowX !== 'visible') r = [Math.max(r[0], x), r[1], Math.min(r[2], x + up.clientWidth * sx), r[3]];
      if (s.overflowY !== 'visible') r = [r[0], Math.max(r[1], y), r[2], Math.min(r[3], y + up.clientHeight * sy)];
    }
    return r[2] > r[0] && r[3] > r[1] && clear(n) && opaque(n) ? r : null;
  };
  const box = (r) => [r[0], r[1], r[2] - r[0], r[3] - r[1]].map(round);
  const nine = (r) => [1, 3, 5].flatMap((i) => [1, 3, 5].map((j) => [r[0] + (r[2] - r[0]) * i / 6, r[1] + (r[3] - r[1]) * j / 6]));
  // Each available control with the box a press meets it on: its own, or for an input that shows nothing of its own
  // (transparent or without size, as a switch's checkbox over its track) a label of it that shows, which operates it.
  const controls = [...document.querySelectorAll(CONTROLS)].filter((n) => !n.parentElement.closest(CONTROLS)
    && !n.matches(':disabled, [aria-disabled="true"]') && style(n).pointerEvents !== 'none').map((n) => {
    const own = seen(n), label = !own && clear(n) && opaque(n.parentElement) && [...(n.labels || [])].find(seen);
    return label ? [n, label, seen(label)] : [n, n, own];
  }).filter(([, , r]) => r);
  const probe = document.createElement('div');
  probe.style.cssText = 'position:absolute;visibility:hidden;pointer-events:none;box-shadow:var(--elev-float)';
  document.documentElement.append(probe);
  const float = style(probe).boxShadow;
  probe.remove();
  const carrier = (n) => { let at = n; while (at && !out(at)) at = at.parentElement; return at; };  // itself, or above it
  const alone = (up, n) => {  // every box from the carrier down to the layer holds nothing else
    for (let at = n; at !== up; at = at.parentElement) if (at.parentElement.children.length > 1) return false;
    return true;
  };
  const same = (a, b) => { const p = a.getBoundingClientRect(), q = b.getBoundingClientRect();
    return Math.max(Math.abs(p.left - q.left), Math.abs(p.top - q.top), Math.abs(p.right - q.right), Math.abs(p.bottom - q.bottom)) <= 1; };
  const lifted = (n) => { const up = carrier(n); return up && same(up, n) ? up : n; };
  const layers = [
    ...[...document.querySelectorAll('.toast-stack')].flatMap((stack) => (style(stack).pointerEvents === 'none'
      ? [...stack.querySelectorAll(':scope > .toast:not(.is-hiding)')] : [stack]).map((n) => ['notice', n, lifted(n)])),
    ...(float === 'none' ? [] : controls.filter(([n]) => style(n).boxShadow.includes(float))
      .map(([n]) => ['floating command', n, lifted(n)])),
    ...[...document.querySelectorAll(LAYERS)].filter((n) => !n.parentElement.closest(LAYERS)).flatMap((n) => {
      const up = carrier(n), carried = up && alone(up, n);
      return carried || n.matches('[aria-modal="true"], dialog:modal')
        ? [[n.matches('[role="menu"], [role="listbox"]') ? 'menu' : 'sheet', n, carried ? up : n]] : [];
    }),
  ].map(([kind, n, lift]) => [kind, n, lift, seen(n)]).filter(([, , , r]) => r);
  return { available: controls.length, layers: layers.map(([kind, layer, lift, edge]) => {
    const over = [];
    for (const [control, press, own] of controls) {
      const r = [Math.max(edge[0], own[0]), Math.max(edge[1], own[1]), Math.min(edge[2], own[2]), Math.min(edge[3], own[3])];
      if (lift.contains(press) || press.contains(lift) || !(r[2] > r[0] && r[3] > r[1])) continue;
      const taken = nine(r).filter(([x, y]) => {
        const hits = document.elementsFromPoint(x, y), under = hits.find((n) => !lift.contains(n));
        return layer.contains(hits[0]) && Boolean(under) && press.contains(under);
      }).length;
      if (!taken) continue;
      const row = { control: name(control), box: box(own), overlap: box(r), taken };
      // A menu or a sheet may cover what lies under it: where a press still reaches a control is read for the others.
      if (kind !== 'menu' && kind !== 'sheet') {
        row.reachable = nine(own).filter(([x, y]) => press.contains(document.elementFromPoint(x, y))).length;
      }
      over.push(row);
    }
    return { kind, cover: name(layer), box: box(edge), over };
  }) };
}"""

KINDS = ("notice", "floating command", "menu", "sheet")  # the order a reason names them in
LIES_ON = ("notice", "floating command")  # they leave other controls reachable; a menu or sheet may cover what lies under


def judge_cover(measured: list[dict] | None, unavailable: str = "") -> dict:
    """What covers what, from measurements: a notice or a floating command lying on an available control that a press
    reaches at none of the nine points read across it leaves that control unreachable and warns, with both, their
    boxes, the overlap and the points it takes; one over part of a control a press still reaches is a fact with that
    reach, named in the reason, and reads clean. What a menu or a sheet lies over is counted beside it and never warns
    (its reach is not read). Counts are of overlaps, a layer's with a control: two notices on one control are two.
    Every layer measured is in the observations with its box. A walk that met none of these layers measured nothing
    (not_run); a page that did not open, or whose cover read failed (named with its error), leaves it incomplete
    (not_run unless a control is already left unreachable); a page no row opens is named."""
    if unavailable:
        return result("floating_cover", NOT_RUN, unavailable)
    views = measured or []
    lying, seen, kinds = [], [], Counter()
    for view in views:
        for layer in view.get("layers", []):
            where = {"page": view["page"], "viewport": view["viewport"], "kind": layer["kind"], "cover": layer["cover"]}
            kinds[layer["kind"]] += 1
            seen.append({**where, "box": layer["box"], "over": len(layer["over"])})
            if layer["kind"] in LIES_ON:
                lying += [{**where, "cover_box": layer["box"], **control, "lies_on": True} for control in layer["over"]]
    unreached = [row for row in lying if not row.get("reachable")]
    reach = sorted(row["reachable"] for row in lying if row.get("reachable"))
    drawn = [view for view in views if "layers" in view]
    missing = [{"page": v["page"], "viewport": v["viewport"], "missing": v["missing"]} for v in views if v.get("missing")]
    unread = [{"page": v["page"], "viewport": v["viewport"], "cover_error": v["cover_error"]} for v in views if v.get("cover_error")]
    unwalked = [{"page": v["page"], "viewport": v["viewport"], "not_walked": v["not_walked"]} for v in views if v.get("not_walked")]
    allowed = sum(row["over"] for row in seen if row["kind"] not in LIES_ON)
    walked = (f"{', '.join(f'{kinds[kind]} {kind}(s)' for kind in KINDS if kinds[kind])} on {len(drawn)} page view(s), "
              f"against {sum(view.get('available', 0) for view in drawn)} available control(s)")
    notes = "".join(f"; {note}" for note in (
        reach and f"{len(reach)} overlap(s) cover part of a control, each still reached at "
                  f"{reach[0]}{f' to {reach[-1]}' if reach[-1] != reach[0] else ''} of 9 points",
        allowed and f"{allowed} overlap(s) with a menu or a sheet, which may cover what lies under it while it owns "
                    "the interaction",
        missing and f"{len(missing)} page view(s) did not open",
        unread and f"{len(unread)} page view(s) not measured ({unread[0]['cover_error']})",
        unwalked and f"not walked: {', '.join(sorted({row['page'] for row in unwalked}))} (no sidebar row opens it)") if note)
    facts = lying + seen + missing + unread + unwalked
    rule = "an available control that a press reaches at none of the nine points read across it"
    if unreached:
        return result("floating_cover", WARN, f"{len(unreached)} overlap(s) of a notice or a floating command on {rule}; "
                      f"{walked}{notes}", facts)
    if not seen:
        return result("floating_cover", NOT_RUN, f"no notice, floating command, menu or sheet on the {len(drawn)} page "
                      f"view(s) drawn: nothing to measure{notes}", facts)
    if missing or unread:
        return result("floating_cover", NOT_RUN, f"incomplete: no notice or floating command lies on {rule}; "
                      f"{walked}{notes}", facts)
    return result("floating_cover", CLEAN, f"no notice or floating command lies on {rule}; {walked}{notes}", facts)


# ---- the report ----------------------------------------------------------------------------------------------------------

def report(band: dict, web: pathlib.Path = WEB, debt_path: pathlib.Path = DEBT_PATH, cover: dict | None = None) -> dict:
    """The three checks side by side; a caller that measured the line alone gives no ``cover``, which then says so."""
    cover = cover or result("floating_cover", NOT_RUN, "not measured by this caller")
    checks = [band, check_scale(web, debt_path), cover]
    return {"advisory": True, "checks": checks, "summary": {c["check"]: c["status"] for c in checks}}


def _viewport(text: str) -> tuple[int, int]:
    width, height = text.lower().split("x")
    return int(width), int(height)


def _chrome(text: str) -> tuple[float, ...]:
    values = tuple(float(part) for part in text.split(","))
    if len(values) not in (2, 3):
        raise argparse.ArgumentTypeError("TOP,START or TOP,START,MID in CSS px")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="", help="a running Ouroboros UI to draw (without it the line and cover checks are not_run)")
    parser.add_argument("--engine", default="chromium", choices=("chromium", "webkit"))
    parser.add_argument("--viewport", action="append", type=_viewport, help="WIDTHxHEIGHT in CSS px; repeatable")
    parser.add_argument("--window-chrome", type=_chrome, help="TOP,START[,MID]: what the macOS shell writes, in CSS px")
    parser.add_argument("--web", type=pathlib.Path, default=WEB, help="the web folder whose sheets are read")
    parser.add_argument("--debt", type=pathlib.Path, default=DEBT_PATH, help="the recorded scale debt")
    parser.add_argument("--out", type=pathlib.Path, help="write the JSON report here (else it is printed)")
    parser.add_argument("--write-debt", action="store_true", help="record today's off-scale literals as the debt and stop")
    args = parser.parse_args(argv)
    if args.write_debt:
        sheets = first_party_sheets(args.web)
        if not sheets:  # an empty measurement never rewrites the record
            parser.error(f"no first-party style sheet under {args.web}: {args.debt} is left as it is")
        count = write_debt(args.debt, scale_literals(sheets, args.web.parent))
        print(f"recorded {count} off-scale literal(s) in {args.debt}")
        return 0
    measured, unavailable = draw(args.url, args.engine, args.viewport or ((1280, 860), (390, 844)), args.window_chrome)
    data = report(judge_band(measured, unavailable), args.web, args.debt, cover=judge_cover(measured, unavailable))
    text = json.dumps(data, indent=1, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    for check in data["checks"]:
        print(f"{check['check']}: {check['status']} - {check['reason']}", file=sys.stderr)
    return 0  # advisory: whatever the checks found


if __name__ == "__main__":
    raise SystemExit(main())
