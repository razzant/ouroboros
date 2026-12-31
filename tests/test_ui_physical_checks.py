"""The advisory checks of physical facts on the finished screen (devtools/ui_physical_checks.py; #4383, owner decision
27.11.2026): each check says clean, warn or not_run with its reason and its facts, an unavailable page is not_run and
never clean, what was not measured is said, and the run exits 0 whatever it finds. No browser starts here: the line
and cover checks are judged from measurements in the shape the page's scripts return (their browser side is
test_ui_physical_checks_browser.py), and the scale check reads sheets written for the case. The cover check follows
DESIGN §10 "Layers and dismissal" (owner decision 30.11.2026): a notice or a floating command leaves other available
controls reachable, and a menu or sheet may cover what lies under it while it owns the interaction. It warns where a
press reaches a control under a notice or a floating command at none of the nine points read across it; a partial
overlap is a fact with its reach."""
from __future__ import annotations

import builtins
import importlib.util
import json
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import devtools.ui_physical_checks as checks


def _web(tmp_path: pathlib.Path, css: str) -> pathlib.Path:
    web = tmp_path / "web"
    web.mkdir(exist_ok=True)
    (web / "page.css").write_text(css, encoding="utf-8")
    return web


def _debt(tmp_path: pathlib.Path, entries: list) -> pathlib.Path:
    path = tmp_path / "debt.json"
    path.write_text(json.dumps({"about": "test", "entries": entries}), encoding="utf-8")
    return path


def test_a_value_is_off_the_scale_only_when_it_carries_a_literal_length_or_an_unknown_weight():
    on = [("padding", "0 var(--space-3)"), ("gap", "calc(var(--space-2) * 2)"), ("margin", "0"), ("margin", "0px auto"),
          ("border-radius", "50%"), ("border-radius", "var(--radius-inner)"), ("box-shadow", "none"),
          ("box-shadow", "var(--elev-rest)"), ("padding", "var(--x, 12px)"), ("font-weight", "600"),
          ("font-weight", "var(--w)"), ("font-weight", "normal"), ("padding", "calc(4vh + var(--inset-top)) 0"),
          ("box-shadow", "var(--elev-float), 0 0 0 100vmax var(--scrim)"), ("backdrop-filter", "var(--glass)"),
          ("-webkit-backdrop-filter", "none"), ("filter", "brightness(.95)")]
    off = [("padding", "10px 12px"), ("gap", "calc(var(--space-2) + 2px)"), ("margin-inline", "-11px"),
           ("border-radius", "6px"), ("box-shadow", "0 0 0 2px var(--focus-ring)"), ("padding", "0.5em"),
           ("font-weight", "700"), ("font-weight", "bold"), ("padding-top", "12px !important"), ("border-radius", "2ch"),
           ("gap", "1lh"), ("margin", "0 1pt"), ("backdrop-filter", "blur(10px)"), ("filter", "drop-shadow(0 1px 2px #000)")]
    assert [value for prop, value in on if checks.off_scale(prop, value)] == []
    assert [value for prop, value in off if not checks.off_scale(prop, value)] == []


def test_only_declarations_are_read_never_a_feature_querys_condition(tmp_path):
    css = ("@supports not ((backdrop-filter: blur(1px)) or (gap: 3px)) {\n  .a {\n    backdrop-filter: blur(1px);\n  }\n}\n"
           ".b {\n  gap:\n    3px;\n}\n")
    found = checks.scale_literals([_web(tmp_path, css) / "page.css"], tmp_path)
    assert found == {("web/page.css", "backdrop-filter", "blur(1px)"): [3], ("web/page.css", "gap", "3px"): [7]}


def test_the_scale_check_warns_on_a_literal_beyond_the_recorded_debt_with_its_place(tmp_path):
    web = _web(tmp_path, "/* padding: 99px */\n.a { padding: 10px 12px; }\n.b {\n  gap: var(--space-2);\n  border-radius: 6px;\n}\n")
    debt = _debt(tmp_path, [["web/page.css", "padding", "10px 12px", 1]])
    found = checks.check_scale(web, debt)
    assert found["status"] == "warn", found
    assert found["observations"] == [{"sheet": "web/page.css", "property": "border-radius", "value": "6px", "lines": [5],
                                      "recorded": 0, "now": 1}], "a comment is no declaration; the recorded literal is no news"
    # The same sheet with that literal recorded: clean, nothing to say but what was read and what was taken as given.
    clean = checks.check_scale(web, _debt(tmp_path, [["web/page.css", "padding", "10px 12px", 1],
                                                     ["web/page.css", "border-radius", "6px", 1]]))
    assert (clean["status"], clean["observations"]) == ("clean", [])
    assert "1 sheet(s) read" in clean["reason"] and "var()" in clean["reason"], clean


def test_a_debt_larger_than_the_sheets_is_reported_so_the_list_can_shrink(tmp_path):
    web = _web(tmp_path, ".a { padding: 10px; }\n")
    found = checks.check_scale(web, _debt(tmp_path, [["web/page.css", "padding", "10px", 3], ["web/gone.css", "gap", "6px", 1]]))
    assert found["status"] == "clean" and "--write-debt" in found["reason"], found
    assert [(row["sheet"], row["recorded"], row["now"]) for row in found["observations"]] == [
        ("web/gone.css", 1, 0), ("web/page.css", 3, 1)]


def test_without_a_readable_debt_the_scale_check_is_not_run_never_clean(tmp_path):
    web = _web(tmp_path, ".a { padding: 0; }\n")
    for debt in (tmp_path / "missing.json", _debt(tmp_path, None)):
        found = checks.check_scale(web, debt)
        assert found["status"] == "not_run" and "--write-debt" in found["reason"], found


def test_no_sheet_to_read_is_not_run_and_never_empties_the_record(tmp_path, capsys):
    debt = _debt(tmp_path, [["web/page.css", "padding", "10px", 1]])
    recorded = debt.read_text(encoding="utf-8")
    (tmp_path / "empty").mkdir()
    for web in (tmp_path / "absent", tmp_path / "empty"):
        found = checks.check_scale(web, debt)
        assert (found["status"], found["observations"]) == ("not_run", []) and str(web) in found["reason"], found
        with pytest.raises(SystemExit) as refused:
            checks.main(["--write-debt", "--web", str(web), "--debt", str(debt)])
        assert refused.value.code == 2 and "left as it is" in capsys.readouterr().err
        assert debt.read_text(encoding="utf-8") == recorded, "an empty measurement never rewrites the record"
    # A folder with its sheet is read and written as before.
    assert checks.check_scale(_web(tmp_path, ".a { padding: 10px; }\n"), debt)["status"] == "clean"


def test_write_debt_records_todays_literals_and_the_next_run_is_clean(tmp_path):
    web = _web(tmp_path, ".a { padding: 10px; margin: 0 4px; font-weight: 700; }\n.b { padding: 10px; }\n")
    debt = tmp_path / "debt.json"
    assert checks.main(["--write-debt", "--web", str(web), "--debt", str(debt)]) == 0
    assert json.loads(debt.read_text(encoding="utf-8"))["entries"] == [
        ["web/page.css", "font-weight", "700", 1], ["web/page.css", "margin", "0 4px", 1], ["web/page.css", "padding", "10px", 2]]
    assert checks.check_scale(web, debt)["status"] == "clean"


# ---- the line: measurements in the shape BAND_JS returns -------------------------------------------------------------

def _control(name, top, height=30.0, left=0.0):
    return {"control": name, "box": [left, top, 40.0, height]}


def _view(*bands, page="files", window=None, telegram=None, device_px=0.5):
    return {"page": page, "viewport": "v", "devicePx": device_px, "window": window, "telegram": telegram,
            "bands": [{"band": band, "own": own, "controls": controls} for band, controls, own in bands]}


def _band(controls, band="page header", own=""):
    return band, controls, own


def _off(found):
    return [(row["page"], row["control"], row["delta"]) for row in found["observations"] if row.get("off")]


MAC = {"mid": 25.5, "row": 51.0}  # the owner's window: the lights' centre and the row twice as tall


def test_in_the_macos_window_every_control_stands_on_the_lights_centre():
    aligned = _view(_band([_control("Find", 9.5, 32), _control("New project", 9.5, 32)], "sidebar head"),
                    _band([_control("Refresh", 10.5), _control("Create file", 10.5)]), window=MAC)
    found = checks.judge_band([aligned])
    assert found["status"] == "clean" and found["reason"].startswith("4 control(s) in 2 band(s) on 1 page view(s)"), found
    assert {(row["band"], row["line"], row["source"], row["window"]) for row in found["observations"]} == {
        ("sidebar head", 25.5, "the window: --window-chrome-mid", 25.5), ("page header", 25.5, "the window: --window-chrome-mid", 25.5)}
    # A header standing on the band's own middle (66 / 2), under the lights: the defect the window's line exists for.
    low = checks.judge_band([_view(_band([_control("Refresh", 18), _control("Create file", 18)]), window=MAC)])
    assert low["status"] == "warn" and _off(low) == [("files", "Refresh", 7.5), ("files", "Create file", 7.5)], low


def test_a_row_without_room_for_its_controls_stands_them_on_its_middle_from_the_windows_top():
    # A large Interface size: twice the lights' centre (20) is under a control; the row keeps a control's height (30).
    large = {"mid": 10.0, "row": 30.0}
    floored = _view(_band([_control("Refresh", 0), _control("Create file", 0)]),
                    _band([_control("Find", 0, 32), _control("New project", 0, 32)], "sidebar head"), window=large)
    search = _view(_band([_control("Search settings", 0, 32)]), page="settings", window=large)  # its label's capsule
    found = checks.judge_band([floored, search])
    assert found["status"] == "clean", found
    assert sorted(row["line"] for row in found["observations"]) == [15.0, 16.0, 16.0]
    assert all("lies higher" in row["source"] and row["window"] == 10.0 for row in found["observations"]), found
    # A narrow window at 125 %: the stack layout's row holds its 44px controls; a room's 30px capsules share its middle.
    narrow = {"mid": 16.0, "row": 44.0}
    room = _view(_band([_control("Waiting", 7), _control("Panic", 7)], "room bar"), page="chat", window=narrow)
    circles = _view(_band([_control("Open navigation", 0, 44), _control("New circle", 7)]), page="circles", window=narrow)
    assert checks.judge_band([room, circles])["status"] == "clean"
    # The floor never hides a control off it.
    shifted = _view(_band([_control("Refresh", 0), _control("Create file", 4)]), window=large)
    assert _off(checks.judge_band([shifted])) == [("files", "Create file", 4.0)]


def test_an_older_shell_and_a_browser_compare_each_bands_controls_with_its_leading_control():
    older = {"mid": None, "row": 66.0}  # an older shell reports no centre: its stack row is centred at 28, not 33
    found = checks.judge_band([_view(_band([_control("Open navigation", 6, 44), _control("New circle", 13)]), window=older)])
    assert found["status"] == "clean" and found["observations"][0]["source"] == "the leading control: the window reports no centre"
    browser = checks.judge_band([_view(_band([_control("Refresh", 18), _control("Create file", 22)]))])
    assert browser["status"] == "warn" and _off(browser) == [("files", "Create file", 4.0)], browser
    assert browser["observations"][0]["source"] == "the leading control: no window line"


def test_a_sidebar_head_the_product_keeps_off_the_windows_row_is_compared_within_itself():
    for own in ("crowd", "wrapped"):
        head = [_control("Find", 59, 32), _control("New project", 59, 32)]
        found = checks.judge_band([_view(_band(head, "sidebar head", own), window=MAC)])
        assert found["status"] == "clean" and found["observations"][0]["source"] == checks.OFF_ROW[own], found
        apart = [_control("Find", 59, 32), _control("New project", 70, 32)]
        assert _off(checks.judge_band([_view(_band(apart, "sidebar head", own), window=MAC)])) == [("files", "New project", 11.0)]


def test_in_telegrams_fullscreen_a_rooms_bar_stands_on_telegrams_row():
    row = {"top": 24.0, "height": 44.0}  # the status bar's inset, then Telegram's row of Back and its menu
    on = _view(_band([_control("Waiting", 31), _control("Panic", 31)], "room bar"), page="chat", telegram=row)
    found = checks.judge_band([on])
    assert found["status"] == "clean" and found["observations"][0]["line"] == 46.0, found
    moved = _view(_band([_control("Waiting", 71), _control("Panic", 71)], "room bar"), page="chat", telegram=row)
    assert _off(checks.judge_band([moved])) == [("chat", "Waiting", 40.0), ("chat", "Panic", 40.0)]
    # A page's header without a section's row of its own is compared with its leading control.
    page = checks.judge_band([_view(_band([_control("Open navigation", 24, 44), _control("New circle", 24, 44)]), telegram=row)])
    assert page["observations"][0]["source"] == "the leading control: no window line"


def _section(controls, below=0):
    view = _view(_band(controls), page="circles")
    view["bands"][0].update(telegram_row={"top": 24.0}, below=below)  # the row's top: the status bar's inset
    return view


def test_a_sections_header_in_telegrams_fullscreen_stands_what_it_keeps_on_telegrams_row():
    # 390 px: the row holds the drawer picture alone; the action stands under it by design, said and not compared.
    narrow = checks.judge_band([_section([_control("Open navigation", 24, 44)], below=1)])
    assert narrow["status"] == "clean" and narrow["observations"][0]["line"] == 46.0, narrow
    assert "1 control(s) the layout keeps under Telegram's row" in narrow["reason"], narrow
    assert _off(checks.judge_band([_section([_control("Open navigation", 32, 44)], below=1)])) == [
        ("circles", "Open navigation", 8.0)]
    # 500 px: the action ends the row beside the picture; either one off the row warns.
    wide = [_control("Open navigation", 24, 44), _control("New circle", 24, 44, left=300)]
    assert checks.judge_band([_section(wide)])["status"] == "clean"
    moved = [_control("Open navigation", 24, 44), _control("New circle", 32, 44, left=300)]
    assert _off(checks.judge_band([_section(moved)])) == [("circles", "New circle", 8.0)]


def test_a_centre_more_than_one_device_pixel_off_warns_and_names_the_control():
    measured = [_view(_band([_control("a", 18.0), _control("b", 17.5), _control("c", 18.25)])),
                _view(_band([_control("d", 18.0), _control("e", 22.5)]), page="circles")]
    found = checks.judge_band(measured)
    assert found["status"] == "warn" and _off(found) == [("circles", "e", 4.5)], found
    # Every band measured stays in the report with its line: one page's line beside another's is for the reader.
    assert [(row["page"], row["line"], row["controls"]) for row in found["observations"] if "controls" in row and not row.get("off")] == [
        ("files", 33.0, 3), ("circles", 33.0, 2)]
    # Within a device pixel (half a CSS px at a scale of two): clean. On a scale-one screen 1.0 is within, 1.25 is not.
    assert checks.judge_band(measured[:1])["status"] == "clean"
    assert checks.judge_band([_view(_band([_control("a", 18.0), _control("b", 19.0)]), device_px=1.0)])["status"] == "clean"
    assert checks.judge_band([_view(_band([_control("a", 18.0), _control("b", 19.25)]), device_px=1.0)])["status"] == "warn"


def test_what_was_not_measured_is_said_and_never_reads_clean():
    pair = _view(_band([_control("Refresh", 18), _control("Create file", 18)]))
    single = _view(_band([_control("New circle", 18)]), page="circles")  # one control: nothing to compare it with
    empty = _view(_band([]), page="widgets")
    shut = {"page": "settings", "viewport": "v", "bands": [], "missing": "TimeoutError: Timeout 15000ms exceeded."}
    door = {"page": "hidden", "viewport": "v", "bands": [], "not_walked": "no sidebar row opens it"}
    found = checks.judge_band([pair, single, empty, door])
    assert found["status"] == "clean" and found["reason"].startswith("2 control(s) in 1 band(s) on 1 page view(s)"), found
    assert "2 band(s) without a line" in found["reason"] and "not walked: hidden" in found["reason"], found
    assert [row["page"] for row in found["observations"] if row.get("compared")] == ["circles", "widgets"]
    # A page that did not open: the walk is incomplete, not clean; with a control off its line, it warns.
    incomplete = checks.judge_band([pair, shut])
    assert incomplete["status"] == "not_run" and incomplete["reason"].startswith("incomplete:"), incomplete
    assert {"page": "settings", "viewport": "v", "missing": shut["missing"]} in incomplete["observations"]
    warned = checks.judge_band([_view(_band([_control("Refresh", 18), _control("Create file", 24)])), shut])
    assert warned["status"] == "warn" and "1 page view(s) did not open" in warned["reason"], warned
    # Nothing comparable at all, every page shut included, keeps each reason.
    for views in ([single], [shut], [], [_view(_band([]))]):
        nothing = checks.judge_band(views)
        assert nothing["status"] == "not_run", nothing
    assert checks.judge_band([shut, dict(shut, page="files")])["observations"] == [
        {"page": "settings", "viewport": "v", "missing": shut["missing"]}, {"page": "files", "viewport": "v", "missing": shut["missing"]}]


def _script(path: str):
    spec = importlib.util.spec_from_file_location(f"quiet_{pathlib.Path(path).stem}", checks.REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("tool,engine", [("draw", "webkit"), ("draw", "chromium"), ("probe", "chromium"),
                                         ("wakes", "webkit"), ("wakes", "chromium"), ("guide", "chromium")])
def test_live_checks_install_the_quiet_script_before_opening_widgets(monkeypatch, tool, engine):
    from devtools.e2e_live.ui_probe import UIProbe
    from ouroboros.tools.browser import CHROMIUM_AUDIO_ARGS, quiet_browser_script

    quiet = quiet_browser_script(engine)
    # Importing browser.py can set PLAYWRIGHT_BROWSERS_PATH, so none of these tools may do it.
    monkeypatch.setitem(sys.modules, "ouroboros.tools.browser", None)
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sdk)
    driver = sdk.sync_playwright.return_value
    pw = driver.start.return_value = driver.__enter__.return_value
    launch = getattr(pw, engine).launch
    contexts = [launch.return_value.new_context.return_value]
    if tool == "draw":
        monkeypatch.setattr(checks, "measure_pages", lambda *_: [])
        assert checks.draw("http://example.test", engine, [(640, 480)]) == ([], "")
    elif tool == "probe":
        UIProbe("http://example.test").open().close()
    elif tool == "wakes":
        pw.chromium = pw.webkit = getattr(pw, engine)  # the script starts with Chromium and stops at its first page
        pw.chromium.name = engine
        contexts[0].new_page.side_effect = RuntimeError("page opened")
        wakes = _script("scripts/probe_consciousness_browser.py")
        monkeypatch.setattr(wakes, "ThreadingHTTPServer", MagicMock())  # no port is opened
        with pytest.raises(RuntimeError, match="page opened"):
            wakes.probe(None)
    else:
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setitem(sys.modules, "recipes", SimpleNamespace())
        monkeypatch.setitem(sys.modules, "store", SimpleNamespace(SITE=checks.REPO / "site"))
        guide = _script("site/scripts/screens/take.py")
        monkeypatch.setattr(guide, "Server", MagicMock())  # no port is opened
        monkeypatch.setattr(guide, "take", lambda _server, context, *_: (context.new_page(), []))
        contexts = launch.return_value.new_context.side_effect = [MagicMock() for _ in guide.DEVICES]
        guide.work([("part", {}, device, "en") for device in guide.DEVICES], [], None)
    args = launch.call_args.kwargs.get("args") or []
    assert args[:2] == (list(CHROMIUM_AUDIO_ARGS) if engine == "chromium" else [])
    for ctx in contexts:
        ctx.add_init_script.assert_called_once_with(quiet)
        methods = [call[0] for call in ctx.method_calls]
        assert methods.index("add_init_script") < methods.index("new_page")


def test_nothing_to_draw_is_not_run_with_its_reason(monkeypatch):
    def judged(url):
        measured, why = checks.draw(url)
        assert measured == [] and why, (measured, why)
        return checks.judge_band(measured, why), checks.judge_cover(measured, why)

    for found in judged(""):
        assert found["status"] == "not_run" and "--url" in found["reason"], found
    real_import = builtins.__import__

    def without_playwright(name, *args, **kwargs):
        if name.startswith("playwright"):
            raise ImportError("No module named 'playwright'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_playwright)
    for found in judged("http://127.0.0.1:9"):
        assert found["status"] == "not_run" and "Playwright is not installed" in found["reason"], found


# ---- what covers what: measurements in the shape COVER_JS returns -----------------------------------------------------

def _over(control, taken=9, reachable=0, box=(1180.0, 84.0, 30.0, 30.0)):
    """A control a layer lies on; a menu's or a sheet's (``reachable=None``) carries no reach, which is not read."""
    row = {"control": control, "box": list(box), "overlap": list(box), "taken": taken}
    return row if reachable is None else {**row, "reachable": reachable}


def _layer(kind, cover, *over, box=(900.0, 76.0, 360.0, 48.0)):
    return {"kind": kind, "cover": cover, "box": list(box), "over": list(over)}


def _screen(*layers, page="chat"):
    return {"page": page, "viewport": "v", "available": 40, "layers": list(layers)}


def _lying(found):
    return [(row["kind"], row["cover"], row["control"], row["reachable"]) for row in found["observations"] if row.get("lies_on")]


def test_a_notice_or_a_floating_command_warns_where_it_leaves_a_control_reached_at_none_of_its_points():
    found = checks.judge_cover([_screen(_layer("notice", "Search failed", _over("Close search (Esc)")))])
    assert found["status"] == "warn" and found["reason"].startswith(
        "1 overlap(s) of a notice or a floating command on an available control that a press reaches at none of the "
        "nine points read across it; 1 notice(s) on 1 page view(s), against 40 available control(s)"), found
    assert found["observations"][0] == {
        "page": "chat", "viewport": "v", "kind": "notice", "cover": "Search failed", "cover_box": [900.0, 76.0, 360.0, 48.0],
        "control": "Close search (Esc)", "box": [1180.0, 84.0, 30.0, 30.0], "overlap": [1180.0, 84.0, 30.0, 30.0],
        "taken": 9, "reachable": 0, "lies_on": True}
    # On a corner of a larger control a press still reaches elsewhere (a photo's ••• on its opener): the overlap and
    # that reach are facts and named in the reason, and the control stays reachable, so it reads clean.
    photo = _layer("floating command", "Photo actions", _over("Open photo", reachable=8), box=(183.0, 307.0, 30.0, 30.0))
    corner = checks.judge_cover([_screen(photo)])
    assert corner["status"] == "clean" and _lying(corner) == [("floating command", "Photo actions", "Open photo", 8)], corner
    assert corner["reason"].startswith("no notice or floating command lies on an available control that a press reaches "
                                       "at none of the nine points read across it; 1 floating command(s)"), corner
    assert "; 1 overlap(s) cover part of a control, each still reached at 8 of 9 points" in corner["reason"], corner
    # Beside a control left unreachable the partial overlaps are said all the same, their reach as a range.
    both = checks.judge_cover([_screen(photo, _layer("notice", "Search failed", _over("Find"), _over("Copy", reachable=3)))])
    assert both["status"] == "warn" and both["reason"].startswith("1 overlap(s) of a notice"), both
    assert "2 overlap(s) cover part of a control, each still reached at 3 to 8 of 9 points" in both["reason"], both
    # The counts are of overlaps, a layer's with a control: two notices on one control are two.
    twice = checks.judge_cover([_screen(_layer("notice", "Saved", _over("Find")), _layer("notice", "Search failed", _over("Find")))])
    assert twice["reason"].startswith("2 overlap(s) of a notice or a floating command on an available control"), twice


def test_a_notice_clear_of_controls_and_a_sheet_over_what_lies_under_it_read_clean():
    clear = _screen(_layer("notice", "Saved"))
    sheet = _screen(_layer("sheet", "Search this chat", _over("Copy", reachable=None), _over("Reply", reachable=None)),
                    _layer("menu", "Photo actions"))
    found = checks.judge_cover([clear, sheet])
    assert found["status"] == "clean" and found["reason"].startswith(
        "no notice or floating command lies on an available control that a press reaches at none of the nine points read "
        "across it; 1 notice(s), 1 menu(s), 1 sheet(s) on 2 page view(s), against 80 available control(s); 2 overlap(s) "
        "with a menu or a sheet"), found
    assert [(row["kind"], row["cover"], row["over"]) for row in found["observations"]] == [
        ("notice", "Saved", 0), ("sheet", "Search this chat", 2), ("menu", "Photo actions", 0)]
    # What the sheet lies over is allowed for a menu or a sheet alone: the same place under a notice warns.
    assert _lying(checks.judge_cover([_screen(_layer("notice", "Search failed", _over("Copy")))])) == [
        ("notice", "Search failed", "Copy", 0)]


def test_a_menu_over_a_control_is_counted_and_never_warned():
    # An open menu lies over what lies beside its opener while it owns the interaction (DESIGN §10): an overlap the
    # reason counts, never a warning, and no reach is read under it.
    found = checks.judge_cover([_screen(_layer("menu", "Message actions", _over("Copy", reachable=None)))])
    assert found["status"] == "clean" and found["reason"].endswith(
        "; 1 menu(s) on 1 page view(s), against 40 available control(s); 1 overlap(s) with a menu or a sheet, which may "
        "cover what lies under it while it owns the interaction"), found
    assert [(row["kind"], row["cover"], row["over"]) for row in found["observations"]] == [("menu", "Message actions", 1)]


def test_nothing_measured_is_not_run_and_never_clean():
    shut = {"page": "settings", "viewport": "v", "bands": [], "missing": "TimeoutError: Timeout 15000ms exceeded."}
    door = {"page": "hidden", "viewport": "v", "bands": [], "not_walked": "no sidebar row opens it"}
    for views in ([], [_screen()], [shut], [_screen(), door]):
        nothing = checks.judge_cover(views)
        assert nothing["status"] == "not_run" and "nothing to measure" in nothing["reason"], nothing
    assert checks.judge_cover(None, "no page to draw")["reason"] == "no page to draw"
    # A page that did not open leaves the walk incomplete, not clean; a control a notice already leaves unreachable
    # still warns.
    clear = _screen(_layer("notice", "Saved"))
    incomplete = checks.judge_cover([clear, shut])
    assert incomplete["status"] == "not_run" and incomplete["reason"].startswith("incomplete:"), incomplete
    assert {"page": "settings", "viewport": "v", "missing": shut["missing"]} in incomplete["observations"]
    assert checks.judge_cover([_screen(_layer("notice", "Search failed", _over("Close"))), shut])["status"] == "warn"
    assert "not walked: hidden" in checks.judge_cover([clear, door])["reason"]


def test_a_page_whose_cover_read_failed_leaves_the_walk_incomplete_and_names_the_error():
    # measure_pages keeps the line's reading of such a page and records why its cover was not read.
    failed = {"page": "files", "viewport": "v", "bands": [], "cover_error": "Error: Page.evaluate: Error: injected"}
    found = checks.judge_cover([_screen(_layer("notice", "Saved")), failed])
    assert found["status"] == "not_run" and found["reason"].startswith("incomplete:"), found
    assert "1 page view(s) not measured (Error: Page.evaluate: Error: injected)" in found["reason"], found
    assert {"page": "files", "viewport": "v", "cover_error": failed["cover_error"]} in found["observations"]
    alone = checks.judge_cover([failed])
    assert alone["status"] == "not_run" and "injected" in alone["reason"], alone
    # A control already left unreachable still warns, whatever another page could not read.
    assert checks.judge_cover([_screen(_layer("notice", "Search failed", _over("Close"))), failed])["status"] == "warn"


def test_the_run_reports_every_check_and_exits_zero_on_warn_and_not_run(tmp_path, capsys):
    web = _web(tmp_path, ".a { padding: 13px; }\n")
    out = tmp_path / "report.json"
    assert checks.main(["--web", str(web), "--debt", str(_debt(tmp_path, [])), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["advisory"] is True
    assert data["summary"] == {"top_band_line": "not_run", "scale": "warn", "floating_cover": "not_run"}
    assert "scale: warn" in capsys.readouterr().err


def test_a_caller_that_measured_the_line_alone_keeps_the_reports_old_call(tmp_path):
    # report(band[, web, debt_path]) as before the cover check: the scale reads the sheets given, and the cover check,
    # which such a caller did not measure, says so instead of reading clean.
    band = checks.judge_band([_view(_band([_control("Refresh", 18), _control("Create file", 18)]))])
    web, debt = _web(tmp_path, ".a { padding: 13px; }\n"), _debt(tmp_path, [])
    for data in (checks.report(band, web, debt), checks.report(band, web=web, debt_path=debt)):
        assert data["summary"] == {"top_band_line": "clean", "scale": "warn", "floating_cover": "not_run"}, data
        assert data["checks"][2]["reason"] == "not measured by this caller", data
    assert checks.report(band)["summary"]["floating_cover"] == "not_run"
    measured = checks.judge_cover([_screen(_layer("notice", "Saved"))])
    assert checks.report(band, web, debt, cover=measured)["checks"][2] == measured


def test_the_shells_attributes_can_be_written_into_a_page_served_without_it():
    script = checks.chrome_script((66.0, 79.0, 25.5))
    assert "dataset.windowChrome = 'integrated'" in script
    assert "'--window-chrome-top', '66.0px'" in script and "'--window-chrome-mid', '25.5px'" in script
    assert "--window-chrome-mid" not in checks.chrome_script((66.0, 79.0)), "no centre when the window reports none"
