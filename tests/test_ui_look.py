"""The ui_look extension without a browser: its registration, the places a diff touches, the windows, the engines,
the honest answer without a browser, and the stand child it watches.

The stand itself (`skills/ui_design/references/live_stand.py`) imports Playwright only inside its browser, so its
place plan runs here. A real browser on a real server is `tests/test_ui_look_browser.py`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

REPO = Path(__file__).resolve().parents[1]
SEEDS = REPO / "skills"
STAND = SEEDS / "ui_design" / "references" / "live_stand.py"
PLUGIN = SEEDS / "ui_look" / "plugin.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stand = _load("ui_look_test_stand", STAND)
plugin = _load("ui_look_test_plugin", PLUGIN)


def test_the_bundled_extension_registers_one_read_tool_through_the_real_loader(tmp_path, monkeypatch):
    from ouroboros import extension_loader
    from ouroboros.contracts.skill_manifest import parse_skill_manifest_text
    from ouroboros.skill_builtin import default_on_names, install_builtin_skill
    from ouroboros.skill_loader import save_enabled
    from ouroboros.tool_effects import effect_of
    from tests._shared import clean_extension_runtime_state

    manifest = parse_skill_manifest_text((SEEDS / "ui_look" / "SKILL.md").read_text(encoding="utf-8"))
    assert manifest.is_extension() and manifest.os == "any" and manifest.plugin_api["version"] == "2.6"
    assert set(manifest.permissions) == {"tool", "subprocess", "net", "fs"}
    assert manifest.model_experience.get("what_model_sees") and manifest.model_experience.get("token_effect")
    design = parse_skill_manifest_text((SEEDS / "ui_design" / "SKILL.md").read_text(encoding="utf-8"))
    assert design.is_instruction() and "`ui_look`" in design.body, "ui_design stays an instruction that names the tool"
    assert "ui_look" in default_on_names(SEEDS)

    monkeypatch.setenv("OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS", "true")
    data = tmp_path / "data"
    (data / "skills").mkdir(parents=True)
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", data / "settings.json")
    assert install_builtin_skill("ui_look", drive_root=data, seed_dir=SEEDS, installed_by="owner")["ok"]
    save_enabled(data, "ui_look", True, actor="owner_ui")
    clean_extension_runtime_state()
    try:
        extension_loader.reload_all(data, lambda: {})
        assert "ui_look" in extension_loader.snapshot()["extensions"]
        name = extension_loader.extension_surface_name("ui_look", "look")
        tool = extension_loader.get_tool(name)
        assert tool is not None and tool["wants_ctx"] is True and tool["timeout_sec"] == plugin.TOOL_TIMEOUT_SEC
        assert set(tool["schema"]["properties"]) == {"web_root", "changed", "places", "themes", "engines", "frames",
                                                     "rooms", "budget_sec"}
        prefix = extension_loader.extension_name_prefix("ui_look")
        assert [tool for tool in extension_loader.snapshot()["tools"] if tool.startswith(prefix)] == [name]
        effect = effect_of(name, ext_tool=tool)
        assert (effect.effect, effect.declared) == ("read", True)
    finally:
        clean_extension_runtime_state()


def _web(root: Path) -> Path:
    """A small interface: two pages, a module both import, an app-level panel with its own class, a shell module."""
    files = {
        "index.html": '<html><body><nav class="nav-row"></nav><script type="module" src="/static/app.js"></script>',
        "app.js": "import { initA } from './modules/a.js';\nimport { initB, other as b2 } from './modules/b.js';\n"
                  "import { initPanel } from './modules/panel.js';\nimport { shell } from './modules/shell.js';\n",
        "modules/pages.js": "export const PAGES = [\n  { id: 'alpha', label: 'A', init: 'initA' },\n"
                            "  { id: 'beta', label: 'B', init: 'initB' },\n];\n",
        "modules/a.js": "import { util } from './util.js';\nexport function initA(el) { el.innerHTML = `<div class=\"alpha-card ${x}\">`; }\n",
        "modules/b.js": "import { util } from './util.js';\nexport function initB(el) { el.className = 'beta-row'; }\n",
        "modules/util.js": "export const util = 1;\n",
        "modules/panel.js": "export function initPanel(node) { node.classList.add('panel-own'); }\n",
        "modules/shell.js": "export const shell = 2;\n",
        "modules/unused.js": "export const unused = 3;\n",
        "ui.css": ":root { --gap: 4px; }\n",
        "style.css": "/* parts */\n.alpha-card { color: red; }\n.panel-own { gap: 1px; }\n"
                     "@media (max-width: 500px) { .beta-row { gap: 2px; } }\n",
        "tests/a.test.js": "the interface's own tests are not part of it\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return root


@pytest.mark.parametrize("changed,pages,classes,every", [
    (["web/modules/a.js"], ["alpha"], [], False),
    (["modules/util.js"], ["alpha", "beta"], [], False),
    (["web/modules/panel.js"], [], ["panel-own"], False),
    (["web/modules/shell.js"], [], [], True),
    (["web/ui.css"], [], [], True),
    (["web/modules/unused.js", "ouroboros/loop.py"], [], [], False),
])
def test_named_changes_touch_their_places(tmp_path, changed, pages, classes, every):
    plan = stand.place_plan(_web(tmp_path / "web"), None, changed)
    assert (plan["pages"], plan["classes"], plan["all"]) == (pages, classes, every), plan
    if not (pages or classes or every):
        assert plan["unplaced"] and plan["why"][-1] == "no changed file draws a place"


@pytest.mark.parametrize("edit,pages,classes,every", [
    (lambda css: css, [], [], False),
    (lambda css: css.replace("color: red", "color: blue"), ["alpha"], [], False),
    (lambda css: css.replace("gap: 2px", "gap: 3px"), ["beta"], [], False),
    (lambda css: css.replace("gap: 1px", "gap: 9px"), [], ["panel-own"], False),
    (lambda css: css + ".drawn-nowhere { color: red; }\n", [], ["drawn-nowhere"], False),
    (lambda css: css + ".alpha-card { --card-gap: 4px; }\n", ["alpha"], [], False),
    (lambda css: css + ":root { --tone: red; }\n", [], [], "a token changed in ':root'"),
    (lambda css: css + "button { color: red; }\n", [], [], "'button' names no class"),
    (lambda css: css.replace("max-width: 500px", "max-width: 600px"), ["beta"], [], False),   # a moved breakpoint
    (lambda css: css.replace(".alpha-card { color: red; }\n.panel-own { gap: 1px; }\n",
                             ".panel-own { gap: 1px; }\n.alpha-card { color: red; }\n"), [], [], "the order of its rules changed"),
])
def test_a_draft_stylesheet_touches_where_its_changed_rules_stand(tmp_path, edit, pages, classes, every):
    served, draft = _web(tmp_path / "served"), _web(tmp_path / "draft")
    (draft / "style.css").write_text(edit((served / "style.css").read_text(encoding="utf-8")), encoding="utf-8")
    (draft / "tests" / "a.test.js").write_text("changed, but no part of the interface\n", encoding="utf-8")
    plan = stand.place_plan(draft, served)
    assert (plan["pages"], plan["classes"], plan["all"]) == (pages, classes, bool(every)), plan
    assert plan["changed"] == ([] if (pages, classes, every) == ([], [], False) else ["style.css"])
    if every:
        assert plan["why"] == [f"style.css: {every}, so every place"]


def test_the_plan_reads_the_real_interface_and_no_diff_means_every_place(tmp_path):
    web = REPO / "web"
    files = stand.place_plan(web, None, ["web/modules/files.js"])
    assert files["pages"] == ["files"] and not files["all"]
    # A Dashboard panel and the skill pages of Settings: app.js mounts them, and they are found on screen.
    for module, drawn in (("costs.js", "costs-budget"), ("skills.js", "skills-list-state")):
        plan = stand.place_plan(web, None, [f"web/modules/{module}"])
        assert not plan["pages"] and not plan["all"] and drawn in plan["classes"], plan
    assert stand.place_plan(web, None, ["web/ui.css"])["all"]
    assert stand.place_plan(web)["all"] and stand.place_plan(web, web)["all"]


def test_the_owner_window_comes_from_owner_client_beside_the_other_kind():
    owner, phone = plugin.viewports({"viewport": {"w": 1512, "h": 945}, "device_pixel_ratio": 2, "coarse_pointer": False})
    assert (owner["name"], owner["width"], owner["height"], owner["scale"], owner["touch"]) == ("owner", 1512, 945, 2.0, False)
    assert (phone["width"], phone["height"], phone["touch"]) == (390, 844, True)
    assert [view["name"] for view in plugin.viewports({})] == ["desk", "phone"]
    on_phone = plugin.viewports({"viewport": {"w": 390, "h": 760}, "device_pixel_ratio": 3, "coarse_pointer": True})
    assert [(view["name"], view["width"], view["touch"]) for view in on_phone] == [("owner", 390, True), ("desk", 1440, False)]
    narrow = plugin.viewports({"viewport": {"w": 600, "h": 900}, "device_pixel_ratio": 2, "coarse_pointer": False})
    assert [(view["name"], view["width"]) for view in narrow] == [("owner", 600), ("desk", 1440)]


def _pin(root: Path) -> Path:
    """A browsers root holding exactly the pinned Chromium (its receipt and executable), as the core installs it."""
    from ouroboros import chromium_runtime

    pin = chromium_runtime.host_pin()
    folder = root / pin.directory
    folder.mkdir(parents=True)
    (folder / chromium_runtime.RECEIPT_NAME).write_text(json.dumps(pin.receipt()), encoding="utf-8")
    (folder / pin.executable).write_bytes(b"")
    return folder / pin.executable


FAKE_SDK = '''
import contextlib, os, pathlib, subprocess, sys, time
from types import SimpleNamespace
OWN = pathlib.Path(__file__).parent / "driver" / "package" / ".local-browsers"

@contextlib.contextmanager
def sync_playwright():
    %s
    path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "")
    root = OWN if path == "0" else pathlib.Path(path or "unset")
    yield SimpleNamespace(webkit=SimpleNamespace(executable_path=str(root / %r)))
'''
EXACT = "webkit-2388/Playwright.exe"


def _sdk(tmp_path, monkeypatch, exact=EXACT, at_start="pass"):
    """A Playwright the stand's interpreter imports: it names ``exact`` under its root and starts no driver.

    The tool's own process never starts one. Returns the SDK's own browsers root and the user's default cache."""
    from ouroboros.tools import browser

    package = tmp_path / "site" / "playwright"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "sync_api.py").write_text(FAKE_SDK % (at_start, exact), encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(package.parent))
    monkeypatch.setenv("PLAYWRIGHT_NODEJS_PATH", "/chosen/node")  # so no lookup depends on this machine's pinned Node
    monkeypatch.setitem(sys.modules, "playwright", SimpleNamespace(__file__=str(package / "__init__.py")))
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    monkeypatch.setattr(plugin, "_helper_python", lambda: sys.executable)
    monkeypatch.setattr(browser, "_playwright_managed_path", None)
    monkeypatch.setattr(browser, "_default_browsers_cache", lambda: tmp_path / "default")
    monkeypatch.setattr(browser, "_embedded_windows_browsers_root", lambda: None)  # never a packaged test Python's own
    monkeypatch.setattr(browser, "_sdk_webkit_executable", lambda: pytest.fail("a driver outside the watched child"))
    monkeypatch.setattr(browser, "_install_beside_calls", lambda *a, **k: pytest.fail("unexpected install"))
    return package / "driver" / "package" / ".local-browsers", tmp_path / "default"


def _put(root: Path, build: str) -> Path:
    (root / build).parent.mkdir(parents=True)
    (root / build).touch()
    return root


@pytest.mark.parametrize("exact", [EXACT, "webkit_mac14-arm64_special-2251/pw_run.sh"])
def test_ui_look_hands_the_child_only_a_root_with_exact_webkit(tmp_path, monkeypatch, exact):
    own, default = _sdk(tmp_path, monkeypatch, exact)
    _put(own, "webkit-2336/" + Path(exact).name)
    data, explicit = tmp_path / "data", tmp_path / "explicit"

    def found():
        rows, missing, env = plugin.engine_rows(["webkit"], {}, data)
        assert rows == ([{"engine": "webkit"}] if env else []) and len(missing) == (not env)
        return env.get("PLAYWRIGHT_BROWSERS_PATH") or missing[0]["why"]

    assert f"build {Path(exact).parts[0]} is not installed" in found() and not data.exists()
    _put(default, exact)
    assert found() == str(default)
    cache = _put(data / "playwright-browsers", exact)
    assert found() == str(cache)
    assert "PLAYWRIGHT_BROWSERS_PATH" not in os.environ  # only the children get a setting
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(explicit))
    _put(explicit, "webkit-2336/" + Path(exact).name)
    assert found() == str(cache), "an explicit directory without this build does not hide one the child can use"
    _put(explicit, exact)
    _put(own, exact)
    assert found() == str(explicit), "an explicit directory with this build comes first"
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
    assert found() == str(own)


@pytest.mark.parametrize("at_start,seconds,why", [
    ("raise RuntimeError('the driver broke')", 30, "could not name its WebKit build, so none was looked for: RuntimeError: the driver broke"),
    ("os._exit(3)", 30, "could not name its WebKit build, so none was looked for: exit 3"),
    ("time.sleep(60)", 0.2, "did not name its WebKit build within 0 s"),
], ids=["error", "exit", "slow"])
def test_a_webkit_lookup_that_fails_is_never_called_an_absent_build(tmp_path, monkeypatch, at_start, seconds, why):
    own, _default = _sdk(tmp_path, monkeypatch, at_start=at_start)
    _put(own, EXACT)
    rows, missing, env = plugin.engine_rows(["webkit"], {}, tmp_path / "data", seconds)
    assert (rows, env) == ([], {}) and why in missing[0]["why"] and "not installed" not in missing[0]["why"]


@pytest.mark.parametrize("pin,chosen,driver", [
    ("unreadable", "", None),
    ("not prepared", "", None),
    ("unreadable", "/chosen/node", "/chosen/node"),
    ("prepared", "", "/managed/node"),
    ("no archive", "", "the SDK's own"),
], ids=["unreadable", "unprepared", "chosen", "prepared", "no-archive"])
def test_the_webkit_lookup_takes_the_sdks_own_node_only_where_the_pin_has_none(tmp_path, monkeypatch, pin, chosen, driver):
    from ouroboros import claudexor_runtime, node_runtime, platform_layer

    ran = tmp_path / "ran"  # written by the lookup's child: the Node its driver would start on
    own, _default = _sdk(tmp_path, monkeypatch, at_start=(
        f"pathlib.Path({str(ran)!r}).write_text(os.environ.get('PLAYWRIGHT_NODEJS_PATH', \"the SDK's own\"))"))
    _put(own, EXACT)
    monkeypatch.delenv("PLAYWRIGHT_NODEJS_PATH")
    if chosen:
        monkeypatch.setenv("PLAYWRIGHT_NODEJS_PATH", chosen)
    if pin == "unreadable":
        (tmp_path / "pin.json").write_text("{not json", encoding="utf-8")
        load = claudexor_runtime.load_runtime_pin
        monkeypatch.setattr(claudexor_runtime, "load_runtime_pin", lambda: load(tmp_path / "pin.json"))
    # Windows on Arm and 32-bit Windows have no pinned archive, so they keep the SDK's Node
    monkeypatch.setattr(platform_layer, "node_distribution_platform", lambda: "" if pin == "no archive" else "linux-x64")
    manager = claudexor_runtime.ClaudexorRuntimeManager()  # the real owner of the pin; no Node file, no process
    monkeypatch.setattr(manager, "_resolve_node", lambda *_a, **_k: "/managed/node" if pin == "prepared" else "")
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: manager)
    for probe in ("select_playwright_node", "node_runtime_health"):
        monkeypatch.setattr(node_runtime, probe, lambda *_a, **_k: pytest.fail("a Node probe in the tool's own process"))

    rows, missing, env = plugin.engine_rows(["webkit"], {}, tmp_path / "data")

    if driver:
        assert (rows, missing, env) == ([{"engine": "webkit"}], [], {"PLAYWRIGHT_BROWSERS_PATH": str(own)})
        assert ran.read_text() == driver
    else:
        assert (rows, env) == ([], {}) and not ran.exists(), "no child starts"
        why = missing[0]["why"]
        assert "no reviewed Node" in why and "not installed" not in why
        assert ("runtime_pin_invalid" if pin == "unreadable" else "is not prepared yet") in why


@pytest.mark.parametrize("unreadable", [False, True])
def test_stop_during_the_webkit_lookup_ends_its_whole_tree_and_the_call(tmp_path, monkeypatch, unreadable):
    import time

    ticks = tmp_path / "ticks"
    beat = f"import time\nwhile True:\n    open({str(ticks)!r}, 'ab').write(b'.'); time.sleep(0.05)"
    _sdk(tmp_path, monkeypatch, at_start=f"subprocess.Popen([sys.executable, '-c', {beat!r}]); time.sleep(60)")
    monkeypatch.setattr(plugin.Look, "_run_child", lambda *a: pytest.fail("the stand starts after Stop"))

    def stop_state():  # Stop comes once the lookup's own child is alive
        if not ticks.exists():
            return {"status": "continue"}
        if unreadable:
            raise RuntimeError("the stop store is locked")
        return {"status": "stop", "reason": "cancelled"}

    ctx = SimpleNamespace(task_id="t", task_metadata={}, repo_dir=REPO, drive_root=tmp_path / "data")
    answer = json.loads(plugin.Look(_api(tmp_path, stop_state)).run(ctx, engines=["webkit"]))
    assert (answer["ok"], answer["reason"]) == (False, "stop_unreadable" if unreadable else "stopped"), answer
    size = ticks.stat().st_size
    time.sleep(0.5)
    assert ticks.stat().st_size == size, "the lookup's child outlived it"
    assert not (tmp_path / "data" / "uploads").exists()


def test_the_webkit_lookup_is_part_of_the_looks_time(tmp_path, monkeypatch):
    own, _default = _sdk(tmp_path, monkeypatch, at_start="time.sleep(1.5)")
    _put(own, EXACT)
    given = []
    monkeypatch.setattr(plugin.Look, "_run_child", lambda self, stand, spec, report, env, seconds: given.append(
        (spec["budget_sec"], seconds, env)) or {"exit": 0, "ended": "", "log": ""})
    ctx = SimpleNamespace(task_id="t", task_metadata={}, repo_dir=REPO, drive_root=tmp_path / "data")
    assert json.loads(plugin.Look(_api(tmp_path)).run(ctx, engines=["webkit"], budget_sec=60))["reason"] == "no_report"
    (budget_sec, seconds, env), = given
    assert budget_sec == seconds <= 58.5 and env == {"PLAYWRIGHT_BROWSERS_PATH": str(own)}


@pytest.mark.parametrize("took,work_left,state,refused", [
    (59, 3600, "continue", "under the stand's own minimum"),  # one second: the stand would still run ten
    (50, 3600, "continue", ""),                               # exactly the stand's minimum, and it gets just that
    (60, 3600, "continue", "under the stand's own minimum"),  # nothing is left
    (75, 3600, "continue", "under the stand's own minimum"),  # a stalled disk: less than nothing
    (5, 60, "continue", "too little for a look"),          # the machine slept: only the work's deadline went on
    (5, 3600, "stop", "cancelled"),
], ids=["second-left", "ten-left", "nothing-left", "overrun", "work-deadline", "stop"])
def test_the_stand_starts_only_with_the_time_finding_a_browser_left(tmp_path, monkeypatch, took, work_left, state, refused):
    import time

    from ouroboros import deadline_utils

    facts, given = {"now": 0.0, "work": 3600.0, "status": "continue", "reason": "cancelled"}, []
    monkeypatch.setattr(plugin, "time", SimpleNamespace(monotonic=lambda: facts["now"], time=time.time,
                                                        strftime=time.strftime, localtime=time.localtime))
    monkeypatch.setattr(deadline_utils, "has_deadline", lambda _ctx: True)
    monkeypatch.setattr(deadline_utils, "deadline_remaining_sec", lambda _ctx: facts["work"])
    monkeypatch.setattr(plugin, "engine_rows", lambda *_: facts.update(now=took, work=work_left, status=state) or (
        [{"engine": "webkit"}], [], {}))
    monkeypatch.setattr(plugin.Look, "_run_child", lambda self, stand, spec, report, env, seconds: given.append(
        (spec["budget_sec"], seconds)) or {"exit": 0, "ended": "", "log": ""})
    ctx = SimpleNamespace(task_id="t", task_metadata={}, repo_dir=REPO, drive_root=tmp_path / "data")

    answer = json.loads(plugin.Look(_api(tmp_path, lambda: facts)).run(ctx, budget_sec=60))

    if refused:
        assert (answer["reason"], given) == ("stopped" if state == "stop" else "no_time", []) and refused in answer["message"]
        assert not (tmp_path / "data").exists(), "no file is made for a stand that does not start"
    else:
        assert (answer["reason"], given) == ("no_report", [(60.0 - took, 60.0 - took)])


@pytest.mark.parametrize("work_left,stand_sec", [(115, 25), (99, 9)])
def test_once_a_browser_is_found_the_works_time_need_only_cover_the_stand(tmp_path, monkeypatch, work_left, stand_sec):
    """Before the lookup the work must leave a whole look's minimum; after it, only the stand's own: 25 s left of the
    work's time (beyond the grace) still start the stand with 25, 9 s do not."""
    import time

    from ouroboros import deadline_utils, task_pacing

    facts, given = {"now": 0.0, "work": 3600.0, "status": "continue"}, []
    monkeypatch.setattr(plugin, "time", SimpleNamespace(monotonic=lambda: facts["now"], time=time.time,
                                                        strftime=time.strftime, localtime=time.localtime))
    monkeypatch.setattr(deadline_utils, "has_deadline", lambda _ctx: True)
    monkeypatch.setattr(deadline_utils, "deadline_remaining_sec", lambda _ctx: facts["work"])
    monkeypatch.setattr(task_pacing, "effective_finalization_reserve_sec", lambda _ctx: 0.0)
    monkeypatch.setattr(plugin, "engine_rows", lambda *_: facts.update(now=5, work=work_left) or ([{"engine": "webkit"}], [], {}))
    monkeypatch.setattr(plugin.Look, "_run_child", lambda self, stand, spec, report, env, seconds: given.append(
        (spec["budget_sec"], seconds)) or {"exit": 0, "ended": "", "log": ""})
    ctx = SimpleNamespace(task_id="t", task_metadata={}, repo_dir=REPO, drive_root=tmp_path / "data")

    answer = json.loads(plugin.Look(_api(tmp_path, lambda: facts)).run(ctx, budget_sec=60))

    if stand_sec >= plugin.STAND_MIN_SEC:
        assert (answer["reason"], given) == ("no_report", [(float(stand_sec), float(stand_sec))])
    else:
        assert (answer["reason"], given) == ("no_time", []) and "too little for a look" in answer["message"]


def test_the_stand_looks_for_its_own_minimum_whatever_budget_it_is_given(tmp_path, monkeypatch):
    """Why the tool never starts the stand with less than STAND_MIN_SEC: the stand would take that long anyway."""
    deadlines = []
    monkeypatch.setitem(sys.modules, "playwright", SimpleNamespace(__file__=str(tmp_path / "__init__.py")))
    monkeypatch.setitem(sys.modules, "playwright.sync_api", SimpleNamespace())  # importable; no browser starts
    monkeypatch.setattr(stand, "time", SimpleNamespace(monotonic=lambda: 100.0))
    monkeypatch.setattr(stand, "_look_once", lambda report, plan, engine, viewport, theme, known, deadline, spec, save: (
        deadlines.append(deadline) or "measured"))
    for budget_sec in (1, plugin.STAND_MIN_SEC + 5):
        stand.look({"url": "http://127.0.0.1:9", "places": ["chat"], "viewports": [dict(plugin.DESK)], "themes": ["dark"],
                    "engines": [{"engine": "webkit"}], "budget_sec": budget_sec}, tmp_path / "report.json")
    assert deadlines == [100.0 + plugin.STAND_MIN_SEC, 100.0 + plugin.STAND_MIN_SEC + 5]


def test_without_a_browser_it_says_so_and_starts_no_stand(tmp_path, monkeypatch):
    _sdk(tmp_path, monkeypatch)
    browsers = tmp_path / "browsers"
    (browsers / "chromium-1234" / "chrome-mac").mkdir(parents=True)  # Playwright's own Chromium never counts
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(browsers))
    monkeypatch.setattr(plugin.Look, "_run_child", lambda *a: pytest.fail("no browser, so no stand child"))
    ctx = SimpleNamespace(task_id="t1", task_metadata={}, repo_dir=REPO, drive_root=tmp_path / "data")
    answer = json.loads(plugin.Look(_api(tmp_path)).run(ctx))  # ui_design beside this skill
    assert (answer["ok"], answer["reason"]) == (False, "no_browser") and "the stand was not started" in answer["message"]
    assert {row["engine"] for row in answer["engines"]} == {"chromium", "webkit"}
    assert all("is not installed" in row["why"] for row in answer["engines"]), answer["engines"]
    assert not (tmp_path / "data" / "uploads").exists()

    from ouroboros.tools.browser import CHROMIUM_LAUNCH_ARGS

    executable = _pin(browsers)
    rows, missing, _env = plugin.engine_rows(["chromium", "webkit"], {}, tmp_path / "data")
    assert rows == [{"engine": "chromium", "executable_path": str(executable), "sandbox": True,
                     "args": list(CHROMIUM_LAUNCH_ARGS)}], "the pinned build starts with browse_page's own arguments"
    assert [row["engine"] for row in missing] == ["webkit"]


FAKE_STAND = r'''
import json, sys, time
spec = json.load(open(sys.argv[sys.argv.index("--spec") + 1]))
report = sys.argv[sys.argv.index("--report") + 1]
screen = lambda name, counts, frames: {"screen": name, "place": "files", "tab": None, "engine": "chromium",
    "label": "Chromium 158 headless", "theme": "dark", "viewport": "owner", "size": "1512x945@2", "touch": False,
    "why": "asked for", "counts": counts, "frames": frames, "uneven_rows": [], "long_texts": [],
    "findings": [{"kind": "target-small", "message": "18x18px hit target", "where": "button.x"},
                 {"kind": "contrast-unknown", "message": "sits on image", "where": "p"}] if counts else []}
state = {"plan": {"why": ["asked"], "unplaced": []}, "engines": [{"engine": "chromium", "status": "ran",
         "label": "Chromium 158 headless"}], "screens": [screen("files", {"target-small": 2, "contrast-unknown": 1},
         [spec["frames_dir"] + "/" + spec["frame_prefix"] + "chromium-dark-1512x945-files.png"])],
         "viewports": spec["viewports"], "themes": spec["themes"], "panels": {}, "not_looked": [], "notes": [],
         "spec_seen": spec, "spec_path": sys.argv[sys.argv.index("--spec") + 1], "isolated": sys.flags.isolated,
         "playwright": True, "finished": False,
         "web_root": spec["web_root"], "draft_files_served": 0 if spec["budget_sec"] > 100 else 3}
json.dump(state, open(report, "w"))
if spec["budget_sec"] > 100:
    time.sleep(60)  # a long look, ended by Stop
state["screens"].append(screen("files-two", {}, []))
state["finished"] = True
json.dump(state, open(report, "w"))
'''


@pytest.mark.parametrize("stop_after", [None, 2, "unreadable"])
def test_the_tool_runs_the_stand_child_and_stop_ends_it_keeping_what_it_measured(tmp_path, monkeypatch, stop_after):
    fake = tmp_path / "references" / "live_stand.py"
    fake.parent.mkdir()
    fake.write_text(FAKE_STAND, encoding="utf-8")
    monkeypatch.setattr(plugin, "stand_path", lambda skill_dir="": fake)
    monkeypatch.setattr(plugin, "_helper_python", lambda: sys.executable)
    monkeypatch.setattr(plugin, "engine_rows", lambda *_: (
        [{"engine": "chromium", "executable_path": "/pinned/chrome-headless-shell", "sandbox": True}], [], {}))
    data, polls, draft = tmp_path / "data", [], tmp_path / "draft" / "web"
    draft.mkdir(parents=True)
    (draft / "index.html").write_text("<!doctype html>", encoding="utf-8")

    def stop_state():  # Stop (or a Stop that cannot be read) once the child has written what it saw so far
        polls.append(1)
        written = list((data / "uploads" / "screenshots").glob("*-report.json"))
        if stop_after and written and len(polls) > 2:
            if stop_after == "unreadable":
                raise RuntimeError("the stop store is locked")
            return {"status": "stop", "reason": "cancelled"}
        return {"status": "continue"}

    api = SimpleNamespace(get_runtime_info=lambda: {"data_dir": str(data), "server_port": 8765}, get_stop_state=stop_state)
    surface = {"viewport": {"w": 1512, "h": 945}, "device_pixel_ratio": 2, "ua": "Mozilla/5.0 (Macintosh) AppleWebKit/605"}
    ctx = SimpleNamespace(task_id="task42", task_metadata={"client_surface": surface}, repo_dir=REPO, drive_root=data)

    answer = json.loads(plugin.Look(api).run(ctx, web_root=str(draft), places=["files"], frames="first",
                                             budget_sec=300 if stop_after else 60))

    assert answer["ok"] is True
    report = json.loads(Path(answer["report"]).read_text(encoding="utf-8"))
    seen = report["spec_seen"]
    assert Path(seen["frames_dir"]) == data / "uploads" / "screenshots" and Path(answer["report"]).parent == data / "uploads" / "screenshots"
    assert re.fullmatch(r"look-task42-\d{8}T\d{9}-\d+-", seen["frame_prefix"]), "milliseconds and the process name a call"
    assert seen["places"] == ["files"] and seen["base"] == str(REPO / "web") and report["isolated"] == 0
    assert seen["web_root"] == str(draft)
    assert [(view["name"], view["width"]) for view in seen["viewports"]] == [("owner", 1512), ("phone", 390)]
    assert seen["themes"] == ["dark", "light"] and seen["engines"][0]["executable_path"] == "/pinned/chrome-headless-shell"
    row = answer["summary"][0]
    assert (row["screen"], row["engine"], row["counts"]) == ("files", "Chromium", {"target-small": 2, "contrast-unknown": 1})
    assert row["examples"] == ["target-small: 18x18px hit target (button.x)"]
    assert answer["frames"][0]["engine"] == "Chromium 158 headless" and answer["frames"][0]["file"].endswith("-files.png")
    unserved = [note for note in answer["notes"] if "draft web/ answered no request" in note]
    if stop_after:
        stopped = "stopped (stop_unreadable (the stop store is locked))" if stop_after == "unreadable" else "stopped (cancelled)"
        assert answer["screens_looked"] == 1 and any(stopped in line for line in answer["not_looked"]), answer["not_looked"]
        assert any("before its report was complete" in line for line in answer["not_looked"])
        assert answer["draft_files_served"] == 0 and unserved, "a draft the page never ran is said, not measured as it"
    else:
        assert answer["screens_looked"] == 2 and answer["screens_without_findings"] == ["files-two dark owner Chromium"]
        assert answer["not_looked"] == [] and answer["draft_files_served"] == 3 and not unserved
    assert not Path(report["spec_path"]).exists(), "the spec folder is temporary"


def _api(tmp_path, stop_state=lambda: {"status": "continue"}):
    return SimpleNamespace(get_runtime_info=lambda: {"data_dir": str(tmp_path / "data"), "server_port": 9,
                                                     "skill_dir": str(SEEDS / "ui_look")}, get_stop_state=stop_state)


def test_the_look_fits_the_work_deadline_and_an_unreadable_stop_starts_nothing(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    def at(seconds):
        return {"deadline_at": (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()}

    assert plugin.budget(SimpleNamespace(task_metadata=at(3600)), 480) == (480.0, "")
    seconds, refusal = plugin.budget(SimpleNamespace(task_metadata=at(55)), 480)
    assert seconds < plugin.BUDGET_MIN_SEC and "too little for a look" in refusal
    monkeypatch.setattr(plugin.subprocess, "Popen", lambda *a, **k: pytest.fail("nothing may start"))
    _sdk(tmp_path, monkeypatch)  # the engines are looked up for real: the WebKit lookup is a child too
    late = SimpleNamespace(task_id="t", task_metadata=at(55), repo_dir=REPO, drive_root=tmp_path / "data")
    assert json.loads(plugin.Look(_api(tmp_path)).run(late))["reason"] == "no_time"

    def unreadable():
        raise RuntimeError("the stop store is locked")

    ctx = SimpleNamespace(task_id="t", task_metadata={}, repo_dir=REPO, drive_root=tmp_path / "data")
    answer = json.loads(plugin.Look(_api(tmp_path, unreadable)).run(ctx))
    assert (answer["ok"], answer["reason"]) == (False, "stop_unreadable") and "stop store is locked" in answer["message"]


def test_a_child_on_a_system_copy_shows_that_copy_by_default(tmp_path):
    copy = tmp_path / "copy"
    (copy / "web").mkdir(parents=True)
    (copy / "web" / "index.html").write_text("<!doctype html>", encoding="utf-8")
    child = SimpleNamespace(task_metadata={}, repo_dir=REPO, workspace_mode="self_worktree", workspace_root=str(copy),
                            task_constraint=None)
    assert plugin.web_roots(child, "") == (copy / "web", REPO / "web", "")
    assert plugin.web_roots(SimpleNamespace(task_metadata={}, repo_dir=REPO), "") == (None, REPO / "web", "")


class _Route:
    def __init__(self, url, method="GET"):
        self.request, self.done = SimpleNamespace(url=url, method=method), None

    def fulfill(self, **kw):
        self.done = ("fulfill", kw.get("status"), kw.get("path"))

    def continue_(self):
        self.done = ("continue",)

    def abort(self):
        self.done = ("abort",)


def test_the_draft_answers_for_its_whole_interface_and_the_pinned_build_gets_its_arguments(tmp_path):
    draft = _web(tmp_path / "draft")
    page = stand.Stand(web_root=draft, out=tmp_path / "out", url="http://127.0.0.1:9")
    for url, done in (("http://127.0.0.1:9/static/style.css?v=2", ("fulfill", 200, str(draft / "style.css"))),
                      ("http://127.0.0.1:9/static/modules/gone.js", ("fulfill", 404, None)),   # deleted in the draft
                      ("http://127.0.0.1:9/static/../../etc/hosts", ("fulfill", 404, None)),
                      ("http://127.0.0.1:8/static/illustration.png", ("continue",)),   # another origin's own file
                      ("http://127.0.0.1:9/api/state", ("continue",))):
        route = _Route(url)
        page._http(route, True)
        assert route.done == done, url
    served = _Route("http://127.0.0.1:9/static/modules/gone.js")
    page._http(served, False)   # the served page beside the draft asks the server
    assert served.done == ("continue",) and page.missing_from_root == ["/static/modules/gone.js", "/static/../../etc/hosts"]
    assert page.served_from_root == 1

    launched = []
    pinned = stand.Stand(executable_path="/pinned/chrome-headless-shell", launch_args=["--use-gl=angle"], out=tmp_path,
                         url="http://127.0.0.1:9")
    pinned._pw = SimpleNamespace(chromium=SimpleNamespace(launch=lambda **kw: launched.append(kw)))
    pinned._launch()
    assert launched == [{"headless": True, "executable_path": "/pinned/chrome-headless-shell", "chromium_sandbox": True,
                         "args": ["--use-gl=angle", "--disable-audio-output", "--mute-audio"]}]


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_standalone_stand_protects_the_draft_and_its_twin_before_opening_either_page(tmp_path, monkeypatch, engine):
    from ouroboros.tools.browser import quiet_browser_script

    sdk, browser, contexts = Mock(), Mock(), [Mock(), Mock()]
    sdk.start.return_value = sdk
    launch = getattr(sdk, engine).launch
    launch.return_value = browser
    browser.new_context.side_effect = contexts
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
    monkeypatch.setitem(sys.modules, "playwright.sync_api", SimpleNamespace(sync_playwright=lambda: sdk))
    with stand.Stand(engine=engine, fallback=False, web_root=tmp_path, twin=True, out=tmp_path,
                     url="http://example.test", keep_intercepted=False) as capture:
        assert capture.pages == [ctx.new_page.return_value for ctx in contexts]
        for ctx in contexts:
            ctx.add_init_script.assert_called_once_with(quiet_browser_script(engine))
            methods = [call[0] for call in ctx.method_calls]
            assert methods.index("add_init_script") < methods.index("new_page")
    assert launch.call_args.kwargs.get("args") == (["--disable-audio-output", "--mute-audio"] if engine == "chromium" else None)


@pytest.mark.parametrize("content", [None, "  "])
def test_stand_refuses_a_missing_or_empty_quiet_script(tmp_path, monkeypatch, content):
    monkeypatch.setattr(stand, "REFERENCES", tmp_path)
    if content is not None:
        (tmp_path / "browser_quiet.js").write_text(content, encoding="utf-8")
    capture = stand.Stand(out=tmp_path, url="http://example.test")
    capture._browser = Mock()
    with pytest.raises((FileNotFoundError, RuntimeError), match="browser_quiet.js"):
        capture._context(draft=True)
    capture._browser.new_context.return_value.new_page.assert_not_called()


DRIVEN_SDK = '''
import json, os, pathlib, sys
from types import SimpleNamespace
PACKAGE = pathlib.Path(__file__).parent

class Engine:
    def __init__(self, name, build):
        named = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
        root = PACKAGE / "driver/package/.local-browsers" if named == "0" else pathlib.Path(named or PACKAGE.parents[1] / "default")
        self.name, self.executable_path = name, str(root / build)

    def launch(self, executable_path=None, args=None):
        assert args == (["--disable-audio-output", "--mute-audio"] if self.name == "chromium" else None)
        started = pathlib.Path(executable_path or self.executable_path)
        if not started.is_file():
            raise RuntimeError(f"Executable doesn't exist at {started}")
        core = [name for name in sys.modules if name.split(".")[0] == "ouroboros"]
        print(json.dumps([self.name, str(started), executable_path is not None, core]))
        raise SystemExit   # what would start is known: no browser runs

def sync_playwright():
    engines = {"webkit": Engine("webkit", %r), "chromium": Engine("chromium", %r)}
    return SimpleNamespace(start=lambda: SimpleNamespace(stop=lambda: None, **engines))
'''
CHROMIUM, LINUX, UBUNTU20, MAC14 = ("chromium-1/chrome", "webkit-2388/pw_run.sh", "webkit_ubuntu20.04_x64_special-2092/pw_run.sh",
                                    "webkit_mac14_arm64_special-2251/pw_run.sh")


@pytest.mark.parametrize("wanted,named,kept,started", [
    (LINUX, "", {"app": [LINUX]}, ("app", LINUX)),
    (UBUNTU20, "", {"app": [LINUX, UBUNTU20]}, ("app", UBUNTU20)),
    (LINUX, "", {"app": [MAC14], "default": [LINUX]}, ("default", LINUX)),
    (LINUX, "", {"app": [LINUX], "default": [LINUX]}, ("default", LINUX)),
    (LINUX, "", {"app": [MAC14, UBUNTU20]}, ("default", CHROMIUM)),
    (LINUX, "operator", {"app": [LINUX], "default": [LINUX], "operator": [LINUX]}, ("operator", LINUX)),
    (LINUX, "operator", {"app": [LINUX], "default": [LINUX]}, ("operator", CHROMIUM)),
    (LINUX, "0", {"app": [LINUX], "default": [LINUX]}, ("app", LINUX)),
], ids=["the-apps", "the-apps-for-this-host", "default-beside-another-hosts", "default-first", "only-other-hosts", "operators",
        "operators-without-it", "operators-zero"])
def test_a_direct_stand_starts_the_webkit_its_sdk_names_for_this_host(tmp_path, wanted, named, kept, started):
    """`python live_stand.py capture …` as documented, with nothing of the core: the folder the operator names, else the
    SDK's default, else the app's beside the SDK; in each, only the build the running SDK names for this host counts."""
    package = tmp_path / "site" / "playwright"
    roots = {"app": package / "driver" / "package" / ".local-browsers", "default": tmp_path / "default", "operator": tmp_path / "operator"}
    _put(roots["app"], "ouroboros-cft-150.0.0.0-linux64/chrome-headless-shell")   # the app's Chromium, earlier than the pin
    for root in roots:
        for build in kept.get(root, []) + ([CHROMIUM] if root != "app" else []):
            _put(roots[root], build)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "sync_api.py").write_text(DRIVEN_SDK % (wanted, CHROMIUM), encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "PLAYWRIGHT_BROWSERS_PATH"}
    env.update({"PYTHONPATH": str(package.parent)}, **({"PLAYWRIGHT_BROWSERS_PATH": str(roots.get(named, named))} if named else {}))
    run = subprocess.run([sys.executable, str(STAND), "capture", "--out", str(tmp_path / "out"), "--url", "http://127.0.0.1:9"],
                         env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert run.returncode == 0, run.stderr
    *said, last = run.stdout.splitlines()
    root, build = started
    engine = "chromium" if build == CHROMIUM else "webkit"
    assert json.loads(last) == [engine, str(roots[root] / build), root == "app" and not named, []]
    assert [line.split(" (")[0] for line in said] == ["[live_stand] webkit unavailable"] * (engine == "chromium")


def test_a_frame_that_cannot_be_captioned_and_a_failed_snippet_are_named(tmp_path):
    png, error = stand.caption_frame(b"not a png", "Chromium | draft", 2)
    assert png == b"not a png" and error.startswith("no caption: ")

    class Page:
        def evaluate(self, script, arg=None):
            if "target-small" in script:   # the measure.js snippet
                raise RuntimeError("measure.js threw")
            return [] if "window.__look." in script else None

    found = stand.Stand(out=tmp_path, url="http://127.0.0.1:9").measure(page=Page())
    assert found["layout_error"] == "RuntimeError: measure.js threw"
    assert stand._facts(found)["unmeasured"] == "measure.js failed: RuntimeError: measure.js threw"


class _FakePage:
    def screenshot(self, timeout=None):
        return b"not a png"   # so the frame keeps no caption, and says so

    def evaluate(self, script, arg=None):
        return f"panel-{arg}"   # the one call look() makes itself: what a pressed view opens


class _FakeStand:
    """What look() drives of the Stand, on a page of places alpha and beta (beta with two views) and one room; a test
    may make a place land on its list, a view list pages of its own, the served page lack a place, the page not open one
    or the draft hide a class."""
    made: list = []
    report: Path = Path()
    shell_fails, lists, listed, served_lacks, unopened, draft_hides, addressed = False, (), {}, (), (), False, ()

    def __init__(self, **kw):
        _FakeStand.made.append(kw)
        self.web_root, self.out, self.engine = kw["web_root"], Path(kw["out"]), kw["engine"]
        self.width, self.height, self.scale, self.touch = kw["width"], kw["height"], kw["scale"], bool(kw["touch"])
        self.version, self.twin_error, self.place, self.seen = "1", "", "", []
        self.intercepted, self.dropped_ws, self.served_from_root, self.missing_from_root, self.caption_errors = [], [], 0, [], {}
        self.page, self.twin = _FakePage(), (_FakePage() if kw["twin"] and kw["web_root"] else None)

    def __enter__(self):
        self.seen.append(json.loads(_FakeStand.report.read_text(encoding="utf-8"))["finished"])   # written at the start
        return self

    def __exit__(self, *exc):
        _FakeStand.last = self

    def open(self):
        if _FakeStand.shell_fails:
            raise stand.ShellError("the interface did not load (Timeout 60000ms exceeded)")

    def panels(self):
        return {}

    def places(self):
        return ["alpha", "beta"]

    def nav(self, place):
        if "/" in place:   # a page by its address: one that no list of the place leads to
            return ("" if place in self.addressed else "its page is not shown"), (None if self.twin is None else "")
        self.place = place
        lacks = "the served interface has no such place" if place in self.served_lacks else ""
        return ("did not open" if place in self.unopened else ""), (None if self.twin is None else lacks)

    def tabs(self, page=None):   # the served page lacks the draft's second view
        views = [{"i": 0, "name": "One", "target": "panel-0"}, {"i": 1, "name": "Two", "target": "panel-1"}] if self.place == "beta" else []
        return views[:1] if page is not None and page is self.twin else views

    def inner(self, page=None):
        return [{"i": 10 + i, "name": name, "target": f"panel-{10 + i}"} for i, name in enumerate(self.listed.get(self.view, ()))]

    def landing(self):
        return self.place in self.lists

    def tab(self, index, twin_index=None):
        self.view = index
        return "", (None if self.twin is None else "" if twin_index is not None else "the served interface has no such view")

    def rooms(self):
        return [{"id": "p1", "name": "Room One"}]

    def open_room(self, room_id):
        return "", (None if self.twin is None else "")

    def probe(self, classes, page=None):   # page None is the draft's
        return list(classes) if self.place == "beta" and not (self.draft_hides and page is None) else []

    def on_twin(self, act):
        return act(self.twin) if self.twin is not None else None

    def shot_scroll(self, name, caption="", page=None):
        return []

    def measure(self, limit=6, page=None):
        self.seen.append(json.loads(_FakeStand.report.read_text(encoding="utf-8"))["writes_answered_locally"])
        self.intercepted.append({"method": "POST"})
        counts = {"target-small": 1} if page is self.twin else {"target-small": 2, "text-tiny": 1}
        finding = {"kind": "target-small", "message": "18x18px hit target", "where": "button.x", "value": None}
        return {"uneven_rows": [], "long_texts": [], "layout": {"facts": {"counts": counts}, "findings": [finding]}}


def _look(tmp_path, monkeypatch, **spec):
    served, draft = _web(tmp_path / "served"), _web(tmp_path / "draft")
    monkeypatch.setattr(stand, "Stand", _FakeStand)
    monkeypatch.setitem(sys.modules, "playwright", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "playwright.sync_api", SimpleNamespace())
    _FakeStand.made, _FakeStand.report = [], tmp_path / "report.json"
    spec = {"web_root": str(draft), "base": str(served), "frames_dir": str(tmp_path / "frames"), "frame_prefix": "look-t-",
            "viewports": [{"name": "phone", "width": 390, "height": 844, "scale": 3, "touch": True}], "themes": ["dark"],
            "engines": [{"engine": "webkit"}], "url": "http://127.0.0.1:9", **spec}
    (tmp_path / "frames").mkdir(exist_ok=True)
    return stand.look(spec, _FakeStand.report)


def test_with_a_draft_and_frames_every_screen_is_a_pair_and_rooms_are_asked_for(tmp_path, monkeypatch):
    plan, planning = stand.place_plan, []
    monkeypatch.setattr(stand, "place_plan", lambda *args: (planning.append(_FakeStand.report.is_file()), plan(*args))[1])
    report = _look(tmp_path, monkeypatch, changed=["web/modules/a.js", "web/modules/b.js"], frames="first", rooms=1)
    assert planning == [True], "a Stop while the diff is read still finds a report"
    screens = {s["screen"]: s for s in report["screens"]}
    assert _FakeStand.made[0]["twin"] is True and list(screens) == ["alpha", "beta-one", "beta-two", "room-0-room_one"]
    assert screens["room-0-room_one"]["why"] == "asked for" and screens["beta-one"]["shows"] == "panel-0"
    assert screens["beta-two"]["served"] == {"absent": "the served interface has no such view"}
    for name in ("alpha", "beta-one", "room-0-room_one"):
        screen = screens[name]
        assert screen["version"] == "draft" and screen["new"] == {"target-small": 1, "text-tiny": 1}
        (served,), (draft,) = screen["served"]["frames"], screen["frames"]
        assert "look-t-served-webkit-dark-390x844-3x-touch-" in served and "look-t-draft-webkit-dark-390x844-3x-touch-" in draft
        assert screen["uncaptioned"][draft].startswith("no caption: ")
    assert not any("not told apart" in note for note in report["notes"])
    assert _FakeStand.last.seen[0] is False, "the report is on disk before the browser opens"
    assert _FakeStand.last.seen[-1] >= 2, "each screen writes its counters as it ends, not only the combo"
    answer = json.loads(plugin.summary(report, tmp_path / "report.json", {"exit": 0, "ended": ""}, []))
    assert [frame["version"] for frame in answer["frames"]] == ["served", "draft", "served", "draft", "draft", "served", "draft"]
    assert any("WebKit" in note and "mute" in note for note in answer["notes"])
    assert answer["summary"][0]["new"] == {"target-small": 1, "text-tiny": 1} and answer["frames"][1]["caption_error"]


def test_without_frames_one_page_a_note_and_rooms_or_their_absence_said(tmp_path, monkeypatch):
    report = _look(tmp_path, monkeypatch, changed=["web/modules/a.js"], frames="none", rooms=0)
    assert _FakeStand.made[0]["twin"] is False and all("served" not in s and "new" not in s for s in report["screens"])
    assert any("not told apart" in note and "frames 'first'" in note for note in report["notes"]), report["notes"]
    only_rooms = _look(tmp_path, monkeypatch, changed=["ouroboros/loop.py"], frames="none", rooms=1)
    assert [s["screen"] for s in only_rooms["screens"]] == ["room-0-room_one"], "rooms asked for need no place"
    places = json.loads(plugin.summary(only_rooms, tmp_path / "report.json", {"exit": 0, "ended": ""}, []))["places"]
    assert "the 1 Project room(s) asked for are looked at all the same" in places
    assert not any("nothing to look at" in why for why in places), places
    assert _look(tmp_path, monkeypatch, changed=["ouroboros/loop.py"])["plan"]["why"][-1] == "nothing to look at"
    classes = _look(tmp_path, monkeypatch, changed=["web/modules/panel.js"], frames="none", rooms=0)
    assert [s["screen"] for s in classes["screens"]] == ["beta-one", "beta-two"] and classes["discovered"] == ["phone"]
    assert any("no Project room was opened" in note for note in classes["notes"])


def test_a_shell_that_never_loads_is_a_failed_look_and_an_unfinished_search_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(_FakeStand, "shell_fails", True)
    report = _look(tmp_path, monkeypatch, changed=["web/modules/a.js"], themes=["dark", "light"])
    assert report["screens"] == [] and report["failed"] and len([n for n in report["notes"] if "did not load" in n]) == 2
    answer = json.loads(plugin.summary(dict(report, draft_files_missing=["/static/modules/gone.js"]),
                                       tmp_path / "report.json", {"exit": 0, "ended": ""}, []))
    assert (answer["ok"], answer["reason"]) == (False, "look_failed")
    assert answer["draft_files_missing"] == ["/static/modules/gone.js"], "the import the shell lacked, in the answer"
    monkeypatch.setattr(_FakeStand, "shell_fails", False)
    monkeypatch.setattr(_FakeStand, "probe", lambda self, classes: (_ for _ in ()).throw(RuntimeError("page crashed")))
    broken = _look(tmp_path, monkeypatch, changed=["web/modules/panel.js"])
    assert broken["discovered"] == [] and any("search for the changed classes did not finish" in n for n in broken["notes"])


def _answer(report, tmp_path):
    return json.loads(plugin.summary(report, tmp_path / "report.json", {"exit": 0, "ended": ""}, []))


def test_a_pair_never_frames_a_screen_the_served_page_lacks_and_keeps_a_renamed_view(tmp_path, monkeypatch):
    assert stand._counterparts([{"i": 0, "name": "Spending", "target": "panel-costs"}],
                               [{"i": 3, "name": "Costs", "target": "panel-costs"}]) == {0: 3}, "a renamed tab keeps its view"
    assert stand._counterparts([{"i": 0, "name": "Costs", "target": "panel-new"}],
                               [{"i": 0, "name": "Costs", "target": "panel-costs"}]) == {}, "a label alone is no match"
    monkeypatch.setattr(_FakeStand, "served_lacks", ("beta",))
    monkeypatch.setattr(_FakeStand, "unopened", ("alpha",))
    report = _look(tmp_path, monkeypatch, places=["alpha", "beta"], frames="first")
    assert [s["screen"] for s in report["screens"]] == ["beta-one", "beta-two"], "a place that did not open is not measured"
    assert all(s["served"] == {"absent": "the served interface has no such place"} and "new" not in s for s in report["screens"])
    assert not list((tmp_path / "frames").glob("*-served-*")), "no served frame stands for a screen the served page lacks"
    assert any("the place 'alpha' did not open, so it was not measured" in line for line in report["not_looked"])
    notes = _answer(report, tmp_path)["notes"]
    assert any("no served counterpart" in note and "beta-two dark phone" in note for note in notes), notes


def test_a_class_the_draft_hides_is_looked_at_where_the_served_page_shows_it(tmp_path, monkeypatch):
    monkeypatch.setattr(_FakeStand, "draft_hides", True)
    pair = _look(tmp_path, monkeypatch, changed=["web/modules/panel.js"], frames="first")
    assert [(s["screen"], s["why"]) for s in pair["screens"]] == [("beta-one", "the served page shows .panel-own")]
    alone = _look(tmp_path, monkeypatch, changed=["web/modules/panel.js"], frames="none")
    assert alone["screens"] == [] and alone["discovered"] == ["phone"]
    assert any(line.startswith(".panel-own stood on no screen of the draft") and "frames 'first'" in line
               for line in alone["not_looked"]), alone["not_looked"]
    monkeypatch.setattr(stand, "place_plan", lambda *args: {"all": False, "pages": [], "classes": list("gfedcba"),
                                                            "changed": [], "why": ["changed CSS"], "unplaced": []})
    seven = _look(tmp_path, monkeypatch, frames="none")["not_looked"]
    assert any(line.startswith(".a, .b, .c, .d, .e, .f, .g stood on no screen") for line in seven), "all named: " + str(seven)
    assert stand._dotted(list("edcba")) == ".a, .b, .c, .d, .e", "a single name stands where '1 more' would"


def test_new_findings_are_matched_one_by_one_and_an_unmeasured_page_leaves_them_unknown(tmp_path, monkeypatch):
    def measure(self, limit=6, page=None):   # the draft fixed Save and made Send short: one short target on each
        where = "button#save" if page is self.twin else "button#send"
        return {"uneven_rows": [], "long_texts": [], "layout": {"facts": {"counts": {"target-small": 1}}, "findings": [
            {"kind": "target-small", "message": "80x20px hit target", "where": where, "value": None}]}}

    monkeypatch.setattr(_FakeStand, "measure", measure)
    screen = _look(tmp_path, monkeypatch, places=["alpha"], frames="first")["screens"][0]
    assert screen["new"] == {"target-small": 1} and screen["findings"][0]["new"] is True, screen
    for broken in ("served page", "draft"):
        def failing(self, limit=6, page=None, broken=broken):
            if (page is self.twin) == (broken == "served page"):
                return {"uneven_rows": [], "long_texts": [], "layout_error": "TypeError: snippet failed"}
            return measure(self, limit, page)

        monkeypatch.setattr(_FakeStand, "measure", failing)
        report = _look(tmp_path, monkeypatch, places=["alpha"], frames="first")
        screen, answer = report["screens"][0], _answer(report, tmp_path)
        assert "new" not in screen and f"did not measure the {broken}" in screen["new_unknown"], screen
        assert answer["summary"][0]["new_unknown"] == screen["new_unknown"]
    assert answer["screens_without_findings"] == [] and "snippet failed" in answer["summary"][0]["unmeasured"]

    def clean_draft(self, limit=6, page=None):   # the draft shows nothing, the served page went unmeasured
        if page is self.twin:
            return {"uneven_rows": [], "long_texts": [], "layout_error": "TypeError: snippet failed"}
        return {"uneven_rows": [], "long_texts": [], "layout": {"facts": {"counts": {}}, "findings": []}}

    monkeypatch.setattr(_FakeStand, "measure", clean_draft)
    answer = _answer(_look(tmp_path, monkeypatch, places=["alpha"], frames="first"), tmp_path)
    assert answer["screens_without_findings"] == [], "a failed baseline does not make a clean draft look clean"
    assert "did not measure the served page" in answer["summary"][0]["new_unknown"], answer["summary"]


def test_a_pair_matches_findings_by_the_identity_of_what_they_are_about():
    row = "div.ui-card.section-rows > button.section-row"   # two rows of one renderer share their path

    def found(*items):   # measure.js findings with the identities its keys option gives
        findings = [{"kind": "target-small", "message": "160x20px hit target", "where": where, "value": None, "key": key}
                    for where, key in items]
        return {"uneven_rows": [], "long_texts": [],
                "layout": {"facts": {"counts": {"target-small": len(findings)}}, "findings": findings}}

    skills, mcp = 'button[data-extensions-open="extensions/skills"]', 'button[data-extensions-open="tools"]'
    swapped = found((row, mcp))   # the draft grew Skills and shrank MCP servers, its sibling
    assert stand._mark_new(swapped, found((row, skills))) == {"new": {"target-small": 1}}
    assert swapped["layout"]["findings"][0]["new"] is True
    renamed = found((row + ".new-row", skills))   # a class renamed, the short control unchanged
    assert stand._mark_new(renamed, found((row + ".old-row", skills))) == {"new": {}}
    assert renamed["layout"]["findings"][0]["new"] is False


def test_a_place_that_lands_on_its_list_is_looked_at_before_its_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(_FakeStand, "lists", ("beta",))
    report = _look(tmp_path, monkeypatch, places=["beta"])
    assert [(s["screen"], s["tab"]) for s in report["screens"]] == [("beta", None), ("beta-one", "One"), ("beta-two", "Two")]


def test_the_pages_a_page_lists_are_looked_at_after_it_and_one_page_can_be_asked_for_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(_FakeStand, "listed", {1: ("Deep", "Deeper")})
    screens = lambda report: [(s["screen"], s["shows"], "absent" in (s.get("served") or {})) for s in report["screens"]]   # noqa: E731
    # The served page has no second view, so it has no pages of that view either.
    two = [("beta-two", "panel-1", True), ("beta-two-deep", "panel-10", True), ("beta-two-deeper", "panel-11", True)]
    assert screens(_look(tmp_path, monkeypatch, places=["beta"], frames="first")) == [("beta-one", "panel-0", False), *two]
    alone = _look(tmp_path, monkeypatch, places=["beta/panel-1", "beta/panel-7"], frames="first")
    assert screens(alone) == two, "neither the place's own screen nor its other pages"
    assert "beta has no page 'panel-7'" in alone["notes"]
    assert [line for line in alone["not_looked"] if "was asked for" in line] == [
        "the place 'beta/panel-7' was asked for, yet no screen of it was measured"]


def test_a_page_no_list_leads_to_is_looked_at_by_its_address(tmp_path, monkeypatch):
    """Settings' MCP servers and Sources are found by a search, so no walk over the rows meets them."""
    monkeypatch.setattr(_FakeStand, "addressed", ("beta/tools", "beta/deep/sources"))
    report = _look(tmp_path, monkeypatch, places=["beta/tools", "beta/deep/sources", "beta/panel-0"], frames="first")
    assert [(s["screen"], s["tab"], s["shows"], bool(s.get("served"))) for s in report["screens"]] == [
        ("beta-deep_sources", "deep/sources", "deep/sources", True), ("beta-tools", "tools", "tools", True), ("beta-one", "One", "panel-0", True)]
    assert not [line for line in [*report["notes"], *report["not_looked"]] if "has no page" in line or "was asked for" in line]


def test_views_that_do_not_show_leave_the_search_unfinished_and_a_named_place_unmeasured(tmp_path, monkeypatch):
    presses = []

    def tab(self, index, twin_index=None):
        presses.append(index)
        return "its panel panel-0 does not exist", None

    monkeypatch.setattr(_FakeStand, "tab", tab)
    search = _look(tmp_path, monkeypatch, changed=["web/modules/panel.js"], themes=["dark", "light"])
    assert len(presses) == 4 and search["discovered"] == [], "the second theme searches the views the first could not"
    assert any("search for the changed classes did not finish, 2 place(s), view(s)" in note for note in search["notes"])
    assert sum("does not exist, so it was not measured" in line for line in search["not_looked"]) == 4
    answer = _answer(_look(tmp_path, monkeypatch, places=["beta"]), tmp_path)
    assert (answer["ok"], answer["reason"]) == (False, "look_failed"), answer
    assert any("the place 'beta' was asked for, yet no screen of it was measured" in line for line in answer["not_looked"])


def test_a_pair_cut_off_before_its_draft_stays_named(tmp_path, monkeypatch):
    real, on_disk = stand._version, {}

    def version(stand_, page, theme, screen, spec, version, limit=4, written=lambda path: None):
        if version == "draft":   # the draft's capture times out after the served frame is written
            on_disk.update(json.loads(_FakeStand.report.read_text(encoding="utf-8")))
            raise TimeoutError("draft screenshot timed out")
        return real(stand_, page, theme, screen, spec, version, limit, written)

    monkeypatch.setattr(stand, "_version", version)
    report = _look(tmp_path, monkeypatch, places=["alpha"], frames="first")
    held = [line for line in on_disk["not_looked"] if line.startswith("webkit dark phone: alpha: the served version")]
    assert held and "look-t-served-webkit-dark-390x844-3x-touch-alpha.png" in held[0], on_disk["not_looked"]
    assert held[0] in report["not_looked"] and report["screens"] == []


def test_a_served_frame_left_by_its_broken_scroll_frames_stays_named(tmp_path, monkeypatch):
    on_disk, frame = {}, "look-t-served-webkit-dark-390x844-3x-touch-alpha.png"

    def shot_scroll(self, name, caption="", page=None):
        if page is not None and page is self.twin:   # the served first frame is written, its first scroll frame times out
            on_disk.update(json.loads(_FakeStand.report.read_text(encoding="utf-8")))
            raise TimeoutError("scroll frame timed out")
        return []

    def on_twin(self, act):   # as the Stand's: a twin that fails is closed and named, the draft goes on alone
        try:
            return act(self.twin) if self.twin is not None else None
        except Exception as exc:
            self.twin, self.twin_error = None, f"{type(exc).__name__}: {exc}"

    monkeypatch.setattr(_FakeStand, "shot_scroll", shot_scroll)
    monkeypatch.setattr(_FakeStand, "on_twin", on_twin)
    report = _look(tmp_path, monkeypatch, places=["alpha"], frames="all")
    assert any(frame in line for line in on_disk["not_looked"]), "named on disk when written: " + str(on_disk)
    assert (tmp_path / "frames" / frame).is_file() and [s["screen"] for s in report["screens"]] == ["alpha"]
    assert any(frame in line and "stopped after its frame" in line for line in report["not_looked"]), report["not_looked"]
