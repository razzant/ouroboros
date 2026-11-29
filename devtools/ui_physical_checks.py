"""Advisory checks of physical facts on the finished screen (docs/DESIGN.md "How to build a screen").

The owner's decision of 27.11.2026 (#4383, mechanism 1): a few cheap checks that measure what can be measured and
judge nothing. Each answers ``clean``, ``warn`` or ``not_run`` with its reason and the facts it saw, and the exit code
is 0 whatever they find: the report sits beside review and never gates a commit. Where a page cannot be drawn (no
Playwright, no browser, no page given) the browser check says ``not_run`` and why, never ``clean``.

1. ``top_band_line``: the visible controls of a page's top band stand on one line. In the macOS window that is the
   line the window reports (the shell's ``--window-chrome-mid``, else the middle of the band it reports as
   ``--window-chrome-row``), for every page header and the sidebar's head; where the window reports none (a browser,
   Telegram, a phone) the controls of each header's first row stand on the line of its leading control. A centre more
   than one device pixel off is reported with the control, its box and the delta. The window-chrome browser tests keep
   their own guarantee for Main and Find a project; this walks every page the sidebar offers, at each viewport given.
2. ``scale``: box shadows, corner radii, font weights and spacing in the first-party sheets come from the scale: a
   token (or a calc of tokens), zero, a percentage or a keyword, and the weights 400, 500 and 600. Today's literals
   outside it are the recorded debt (``ui_scale_debt.json``: per sheet, property and value, how many declarations
   carry it). The debt only shrinks: a literal beyond the record warns with its places; a record larger than the
   sheets is reported, to be rewritten with ``--write-debt`` (which is also how a literal someone accepts enters it:
   never by itself). With no sheet to read the check is ``not_run`` and ``--write-debt`` refuses, leaving the record
   as it is. Type sizes, the edge's curve and blur, and the floating objects' material have their own tests and are
   not read here.
3. ``floating_cover``: toasts and floating buttons lying on other controls. ``not_run`` until docs/DESIGN.md says in
   one line what may cover what (a menu or a sheet covers what it owns on purpose); the measurement starts with it.

    python devtools/ui_physical_checks.py [--url http://127.0.0.1:8765] [--engine chromium|webkit]
        [--viewport 1280x860 --viewport 390x844] [--window-chrome TOP,START[,MID]] [--out report.json]
        [--web DIR] [--debt FILE] [--write-debt]

``--window-chrome`` writes what the macOS shell writes (its band's height, the lights' far edge and their centre, in
CSS px) into a page served without the shell; the numbers come from a real window. ``measure_pages`` takes a page a
caller has already opened (a stand over frozen data, a test's fixture) and ``report`` turns measurements into the
three results.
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
COVER_RULE_MISSING = ("docs/DESIGN.md does not say yet in one line what may cover what; the line waits for the owner's "
                      "wording, and this check starts with it")


def result(check: str, status: str, reason: str, observations: Iterable[dict] = ()) -> dict:
    return {"check": check, "status": status, "reason": reason, "observations": list(observations)}


# ---- 2. the scale ----------------------------------------------------------------------------------------------------

_DECLARATION = re.compile(r"(?<![\w-])(box-shadow|border(?:-[a-z]+)*-radius|font-weight|padding(?:-[a-z]+)*"
                          r"|margin(?:-[a-z]+)*|gap|row-gap|column-gap)\s*:\s*([^;{}]+)")
_VAR = re.compile(r"var\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)")
_LENGTH = re.compile(r"(?<![\w.#-])(-?(?:\d+\.?\d*|\.\d+))(?:px|rem|em)\b")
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
                found.setdefault((sheet, prop, value), []).append(text.count("\n", 0, match.start()) + 1)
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
    about = ("Box shadows, radii, font weights and spacing declared outside the scale in the first-party sheets, as "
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
    if grown:
        return result("scale", WARN, f"{len(grown)} literal(s) outside the scale beyond the recorded debt{note}", grown + shrunk)
    return result("scale", CLEAN, f"no literal outside the scale beyond the recorded debt{note}", shrunk)


# ---- 1. the top band's line --------------------------------------------------------------------------------------------

# One page as drawn: each band (a page header; in the macOS window the sidebar's head too), its reference line and
# where the line comes from, and each visible control of its first row with its box and its centre's distance from
# the line. Read-only.
BAND_JS = r"""() => {
  const root = document.documentElement, integrated = root.dataset.windowChrome === 'integrated';
  const reported = parseFloat(getComputedStyle(root).getPropertyValue('--window-chrome-mid'));
  const round = (v) => Math.round(v * 100) / 100;
  const shown = (n) => {
    if (!n.getClientRects().length || n.closest('[hidden], [inert], [aria-hidden="true"]')) return false;
    const b = n.getBoundingClientRect(), s = getComputedStyle(n);
    return b.width > 0 && b.height > 0 && s.visibility !== 'hidden' && b.bottom > 0 && b.top < innerHeight
      && b.right > 0 && b.left < innerWidth;
  };
  const CONTROLS = 'button, a[href], input:not([type="hidden"]), select, summary, [role="button"], [role="tab"], [role="switch"]';
  const name = (n) => (n.getAttribute('aria-label') || n.getAttribute('title') || n.textContent || n.getAttribute('placeholder')
    || n.tagName.toLowerCase()).trim().replace(/\s+/g, ' ').slice(0, 60);
  const probe = document.createElement('div');
  probe.style.cssText = 'position:absolute;visibility:hidden;pointer-events:none;height:var(--window-chrome-row, 0px)';
  root.append(probe);
  const windowRow = probe.getBoundingClientRect().height;
  probe.remove();
  const windowLine = integrated ? (Number.isFinite(reported) ? reported : windowRow / 2) : null;
  const source = !integrated ? 'the leading control of the row: no window line (a browser, Telegram, a phone)'
    : Number.isFinite(reported) ? 'the window: --window-chrome-mid' : "the window's band: it reports no centre";
  const selector = integrated ? '.page.active .page-header, .sidebar-head' : '.page.active .page-header';
  return [...document.querySelectorAll(selector)].filter(shown).map((band) => {
    const controls = [...band.querySelectorAll(CONTROLS)].filter(shown).filter((n) => !n.parentElement.closest(CONTROLS))
      .map((n) => { const b = n.getBoundingClientRect(); return { control: name(n), box: [b.left, b.top, b.width, b.height].map(round), centre: b.top + b.height / 2 }; });
    const first = controls.length ? controls.reduce((a, c) => (c.box[1] < a.box[1] ? c : a)) : null;
    const row = windowLine === null
      ? controls.filter((c) => first && c.box[1] < first.box[1] + first.box[3] && c.box[1] + c.box[3] > first.box[1])
      : controls.filter((c) => c.centre <= windowRow);
    const line = windowLine === null ? (row[0] ? row[0].centre : null) : windowLine;
    return { band: band.classList.contains('sidebar-head') ? 'sidebar head' : 'page header', source,
      line: line === null ? null : round(line), devicePx: round(1 / (window.devicePixelRatio || 1)),
      controls: row.map((c) => ({ control: c.control, box: c.box, delta: round(c.centre - line) })) };
  });
}"""

# Settled: the fonts loaded and every finite animation done (live work's dots loop forever), then two frames for the
# layout after them; a page that never settles is measured after the transport's own bound.
SETTLE_JS = """() => Promise.race([document.fonts.ready.then(() => Promise.all(document.getAnimations()
        .filter((a) => a.effect && a.effect.getTiming().iterations !== Infinity).map((a) => a.finished.catch(() => null))))
    .then(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))),
    new Promise((done) => setTimeout(done, 5000))])"""


def measure_pages(page: Any, viewport: str) -> list[dict]:
    """Every page the sidebar offers, opened by its row in an already drawn UI, with its bands as BAND_JS reads them."""
    measured = []
    for place in page.evaluate("() => [...new Set([...document.querySelectorAll('[data-nav-page]')].map((n) => n.dataset.navPage))]"):
        page.evaluate("id => document.querySelector(`[data-nav-page=\"${id}\"]`).click()", place)
        try:
            page.wait_for_selector(f"#page-{place}.active", timeout=15_000)
        except Exception as exc:  # a page that does not show is a fact of the run, not of the line
            measured.append({"page": place, "viewport": viewport, "bands": [], "missing": f"{type(exc).__name__}"})
            continue
        page.evaluate(SETTLE_JS)
        measured.append({"page": place, "viewport": viewport, "bands": page.evaluate(BAND_JS)})
    return measured


def judge_band(measured: list[dict] | None, unavailable: str = "") -> dict:
    """The line check from measurements: a centre more than one device pixel off its band's line warns. Every band
    measured is in the observations with its line and where the line comes from (a page's line beside another page's
    is a fact for the reader, not a verdict here); a control off its line follows with its box and delta."""
    if unavailable:
        return result("top_band_line", NOT_RUN, unavailable)
    pages = measured or []
    bands = [(page, band) for page in pages for band in page.get("bands", []) if band.get("controls")]
    if not bands:
        return result("top_band_line", NOT_RUN, "no top-band control was drawn on the pages walked")
    def where(page: dict, band: dict) -> dict:
        return {"page": page["page"], "viewport": page["viewport"], "band": band["band"], "source": band["source"], "line": band["line"]}

    seen = [{**where(page, band), "controls": len(band["controls"])} for page, band in bands]
    off = [{**where(page, band), **control, "off": True} for page, band in bands for control in band["controls"]
           if abs(control["delta"]) > band["devicePx"]]
    missing = [{"page": page["page"], "viewport": page["viewport"], "missing": page["missing"]} for page in pages if page.get("missing")]
    walked = f"{sum(row['controls'] for row in seen)} control(s) in {len(seen)} band(s) on {len({(p['page'], p['viewport']) for p, _ in bands})} page view(s)"
    if off:
        return result("top_band_line", WARN, f"{len(off)} of {walked} stand off their band's line", off + seen + missing)
    return result("top_band_line", CLEAN, f"{walked} stand on their band's line", seen + missing)


def chrome_script(spec: tuple[float, ...]) -> str:
    """The attributes the macOS shell writes (launcher_window_chrome.py), for a page served without it."""
    top, start, *mid = spec
    props = [("--window-chrome-top", top), ("--window-chrome-start", start)] + ([("--window-chrome-mid", mid[0])] if mid else [])
    sets = "".join(f"r.style.setProperty('{name}', '{value}px');" for name, value in props)
    return ("(() => { const set = () => { const r = document.documentElement; r.dataset.windowChrome = 'integrated';"
            f"{sets} }}; if (document.documentElement) set(); else new MutationObserver((_, o) => {{"
            " if (document.documentElement) { o.disconnect(); set(); } }).observe(document, { childList: true }); })();")


def run_top_band(url: str, engine: str = "chromium", viewports: Iterable[tuple[int, int]] = ((1280, 860), (390, 844)),
                 window_chrome: tuple[float, ...] | None = None) -> dict:
    if not url:
        return judge_band(None, "no page to draw: give --url of a running Ouroboros UI")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        return judge_band(None, f"Playwright is not installed here ({exc})")
    measured: list[dict] = []
    try:
        with sync_playwright() as pw:
            browser = getattr(pw, engine).launch(headless=True)
            try:
                for width, height in viewports:
                    page = browser.new_page(viewport={"width": width, "height": height})
                    if window_chrome:
                        page.add_init_script(chrome_script(window_chrome))
                    page.goto(url, wait_until="domcontentloaded", timeout=60_000)
                    page.wait_for_selector("[data-nav-page]", timeout=60_000)
                    measured += measure_pages(page, f"{width}x{height} {engine}")
                    page.close()
            finally:
                browser.close()
    except Exception as exc:  # no browser, no server, a closed target: the screen was not drawn, so nothing is known
        return judge_band(None, f"the page could not be drawn: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
    return judge_band(measured)


# ---- 3. what covers what -----------------------------------------------------------------------------------------------

def check_floating_cover() -> dict:
    return result("floating_cover", NOT_RUN, COVER_RULE_MISSING)


# ---- the report ----------------------------------------------------------------------------------------------------------

def report(band: dict, web: pathlib.Path = WEB, debt_path: pathlib.Path = DEBT_PATH) -> dict:
    checks = [band, check_scale(web, debt_path), check_floating_cover()]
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
    parser.add_argument("--url", default="", help="a running Ouroboros UI to draw (without it the line check is not_run)")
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
    band = run_top_band(args.url, args.engine, args.viewport or ((1280, 860), (390, 844)), args.window_chrome)
    data = report(band, args.web, args.debt)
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
