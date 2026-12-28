"""Tests for browser state isolation and infrastructure error detection."""
import json
import pathlib
import os
from functools import partial
import socket
import sys
import types

import pytest

import ouroboros.tools.browser as browser_mod
from ouroboros import browser_policy, chromium_runtime
from tests._browser_fakes import close_generations, coro, install_async_api, run_on

_blocked = partial(browser_policy.browser_url_block_reason, restricted=True)
_embedded_windows_root = browser_mod._embedded_windows_browsers_root  # the real lookup, for the Windows overlay tests


def _pinned_layout(root: pathlib.Path, receipt: dict | None = None) -> pathlib.Path:
    """A browsers root holding this host's exact pin, as ``chromium_runtime.install`` publishes it."""
    pin = chromium_runtime.host_pin()
    directory = root / pin.directory
    directory.mkdir(parents=True)
    (directory / pin.executable).write_text("stub", encoding="utf-8")
    (directory / chromium_runtime.RECEIPT_NAME).write_text(json.dumps(receipt or pin.receipt()), encoding="utf-8")
    return directory / pin.executable


@pytest.fixture(autouse=True)
def pinned_driver_node(monkeypatch):
    # These tests fake the SDK and browser files; driver Node selection: test_node_runtime_policy.py.
    from ouroboros import node_runtime
    monkeypatch.setattr(node_runtime, "select_playwright_node", lambda **kwargs: "/fixture/node")


@pytest.fixture(autouse=True)
def current_control_binding(tmp_path, monkeypatch):
    from ouroboros import config
    from ouroboros.server_process import record_service_binding
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    record_service_binding(tmp_path, "main", "127.0.0.1", 8765, pid=os.getpid())
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.tools.browser import (
    _is_infrastructure_error,
    cleanup_browser,
    cleanup_browser_handles,
)


class TestInfrastructureErrorDetection:
    """_is_infrastructure_error should detect structural Playwright failures.

    Parametrized in v5.15.x — 7 single-case detection tests collapsed
    into one table (5 truthy infrastructure errors + 2 falsy
    application errors).
    """

    @pytest.mark.parametrize("exc,expected", [
        (RuntimeError("Target page, context or browser has been closed"), True),
        (ValueError("invalid selector"), False),
        (TimeoutError("navigation timeout"), False),
    ])
    def test_classification(self, exc, expected):
        assert _is_infrastructure_error(exc) is expected


class TestBrowserModuleState:
    """Module-level state should be properly initialized."""

    # test_is_infrastructure_error_is_function removed in v5.15.x —
    # `assert callable(...)` on a function imported in this module's
    # imports is trivially true.

    def test_ensure_browser_opens_one_guarded_session_on_its_generation_loop(self, monkeypatch):
        import threading

        routes = []
        contexts = []
        fake_page = types.SimpleNamespace(
            main_frame=object(),
            set_default_timeout=lambda timeout: None,
            on=lambda event, handler: None,
            close=coro(lambda: None),  # a close that fails otherwise is no confirmed close
        )

        def _new_context(**kwargs):
            context = types.SimpleNamespace(
                kwargs=kwargs,
                add_init_script=coro(lambda script: None),
                route=coro(lambda pattern, handler: routes.append((pattern, handler))),
                new_page=coro(lambda: fake_page),
                close=coro(lambda: None),
            )
            contexts.append(context)
            return context

        fake_browser = types.SimpleNamespace(
            new_context=coro(_new_context),
            is_connected=lambda: True,
            close=coro(lambda: None),
            version=chromium_runtime.CHROMIUM_VERSION,
        )
        fake_playwright = types.SimpleNamespace(
            chromium=types.SimpleNamespace(launch=coro(lambda **kwargs: fake_browser)),
            webkit=types.SimpleNamespace(launch=coro(lambda **kwargs: fake_browser)),
            devices={
                "iPhone 13": {
                    "viewport": {"width": 390, "height": 844},
                    "user_agent": "Mobile Safari",
                    "device_scale_factor": 3,
                    "is_mobile": True,
                    "has_touch": True,
                }
            },
            stop=coro(lambda: None),
        )
        monkeypatch.setattr(browser_mod, "_HAS_STEALTH", False)
        monkeypatch.setattr(browser_mod, "_ensure_playwright_installed",
                            lambda *, engine, **_kw: "/pinned/chrome-headless-shell" if engine == "chromium" else None)
        monkeypatch.setattr(
            browser_policy.socket,
            "getaddrinfo",
            lambda host, *args, **kwargs: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
            ] if host == "example.com" else [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))
            ],
        )
        install_async_api(monkeypatch, fake_playwright)

        ctx = types.SimpleNamespace(
            browser_state=types.SimpleNamespace(
                page=None,
                browser=None,
                pw_instance=None,
                last_screenshot_b64=None,
            )
        )
        subagent_ctx = types.SimpleNamespace(
            task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False),
            browser_state=types.SimpleNamespace(
                page=None,
                browser=None,
                pw_instance=None,
                last_screenshot_b64=None,
            )
        )
        try:
            page, generation = browser_mod._ensure_browser(ctx)

            assert page is fake_page
            assert contexts[-1].kwargs["viewport"] == {"width": 1920, "height": 1080}
            assert "Chrome/131.0.0.0" in contexts[-1].kwargs["user_agent"]
            # The session lives on its generation's own loop, never on the calling thread.
            owner_thread = generation._owner._thread
            assert owner_thread.is_alive() and owner_thread.ident != threading.get_ident()
            assert getattr(ctx.browser_state, "_browser_engine", None) == "chromium"
            # One composed guard checks URL and owner-operation identity for every
            # request; the old four path globs are no longer a second policy chain.
            assert len(routes) == 1 and routes[0][0] == "**/*"

            browser_mod._ensure_browser(ctx, engine="webkit", device="iphone 13")[0]
            assert contexts[-1].kwargs["viewport"] == {"width": 390, "height": 844}
            assert contexts[-1].kwargs["is_mobile"] is True
            assert getattr(ctx.browser_state, "_browser_engine", None) == "webkit"
            assert getattr(ctx.browser_state, "_browser_device", None) == "iPhone 13"
            # The replaced Chromium generation closed with its loop.
            assert generation._cleanup_done and not owner_thread.is_alive()

            assert browser_mod._ensure_browser(subagent_ctx)[0] is fake_page
            assert routes and routes[-1][0] == "**/*"
            events = []
            route = types.SimpleNamespace(
                request=types.SimpleNamespace(url="http://127.0.0.1:8765/api/settings", method="GET",
                                              resource_type="document", post_data=None),
                abort=coro(lambda: events.append("abort")),
                continue_=coro(lambda: events.append("continue")),
                # v6.54.3 (review round 8): guard handlers defer non-matching requests
                # DOWN the chain via fallback so earlier-registered blocks stay live.
                fallback=coro(lambda: events.append("fallback")),
            )
            for url in ("http://127.0.0.1:8765/api/settings", "http://192.168.1.1/admin", "http://169.254.1.1/",
                        "http://[::]/", "https://example.com/"):
                route.request.url = url
                run_on(subagent_ctx.browser_state, routes[-1][1](route))
            assert events == ["abort", "abort", "abort", "abort", "continue"]
        finally:
            close_generations(ctx.browser_state, subagent_ctx.browser_state)

    def test_local_readonly_browser_url_guard_resolves_dns_fail_closed(self, monkeypatch):
        def fake_getaddrinfo(host, *args, **kwargs):
            if host == "public.example":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
            if host == "internal.example":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]
            raise socket.gaierror("no such host")

        monkeypatch.setattr(browser_policy.socket, "getaddrinfo", fake_getaddrinfo)

        assert _blocked("ftp://public.example/file")
        assert _blocked("http://127.0.0.1:8765")
        assert _blocked("http://0177.0.0.1/")
        assert _blocked("http://0x7f.0.0.1/")
        assert _blocked("http://2130706433/")
        assert _blocked("http://012.0.0.1/")
        assert _blocked("http://internal.example")
        unavailable = _blocked("http://missing.example")
        assert unavailable.startswith("BROWSER_POLICY_UNAVAILABLE") and "no such host" in unavailable
        assert not _blocked("https://public.example/path")

    def test_dns_failure_is_a_typed_refusal_through_the_dispatcher(self, tmp_path, monkeypatch):
        """The tool returns the policy-unavailable refusal and never opens a browser."""
        from ouroboros.tools.registry import ToolContext, ToolRegistry

        def fake_getaddrinfo(host, *args, **kwargs):
            raise socket.gaierror("no such host")

        monkeypatch.setattr(browser_policy.socket, "getaddrinfo", fake_getaddrinfo)
        monkeypatch.setattr(browser_mod, "_ensure_browser",
                            lambda *_a, **_k: pytest.fail("navigation attempted on an unclassifiable target"))
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / "data",
                          task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False))
        tools = ToolRegistry(tmp_path, ctx.drive_root)
        tools.set_context(ctx)
        result = tools.execute("browse_page", {"url": "http://missing.example/report"})
        assert "BROWSER_POLICY_UNAVAILABLE" in result and "missing.example" in result
        assert ctx.browser_state.browser is None and ctx.browser_state.pw_instance is None

    def test_subagent_screenshot_text_does_not_reference_blocked_send_photo(self):
        ctx = types.SimpleNamespace(
            task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False),
            browser_state=types.SimpleNamespace(last_screenshot_b64=None),
        )

        result = browser_mod._compose_output(ctx, ctx.browser_state, "screenshot", (b"png", ""))

        assert "send_photo" not in result
        assert "analyze_screenshot" in result
        assert ctx.browser_state.last_screenshot_b64

    def test_launches_selected_webkit_engine_without_chromium_args(self):
        import asyncio

        launch_calls = []
        fake_pw = types.SimpleNamespace(
            chromium=types.SimpleNamespace(launch=coro(lambda **kwargs: launch_calls.append(("chromium", kwargs)) or "chromium-browser")),
            webkit=types.SimpleNamespace(launch=coro(lambda **kwargs: launch_calls.append(("webkit", kwargs)) or "webkit-browser")),
        )

        assert asyncio.run(browser_mod._launch_browser_with_fallback(fake_pw, engine="webkit")) == "webkit-browser"

        assert launch_calls == [("webkit", {"headless": True})]


class TestHasPlatformChromium:
    """Only the exact pinned headless shell is a usable Chromium; Playwright's own builds,
    however complete, and a pin directory with a foreign receipt never count."""

    @pytest.mark.parametrize("kind,expected", [
        ("missing", False),
        ("playwright_app", False),
        ("foreign_receipt", False),
    ])
    def test_classification(self, kind, expected, tmp_path):
        if kind == "missing":
            root = tmp_path / "nonexistent"
        else:
            root = tmp_path
        if kind == "playwright_app":
            exe = root / "chromium-1234" / "chrome-mac-x64" / "Chromium.app" / "Contents" / "MacOS" / "Chromium"
            exe.parent.mkdir(parents=True)
            exe.write_text("stub", encoding="utf-8")
        elif kind == "playwright_headless_shell":
            pin = chromium_runtime.host_pin()
            exe = root / "chromium_headless_shell-1234" / pin.folder / pin.executable
            exe.parent.mkdir(parents=True)
            exe.write_text("stub", encoding="utf-8")
        elif kind == "foreign_receipt":
            _pinned_layout(root, {**chromium_runtime.host_pin().receipt(), "version": "151.0.7922.34"})
        elif kind == "pinned":
            _pinned_layout(root)
        assert browser_mod._has_platform_chromium(root) is expected


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("allow_install", [True, False])
def test_driver_node_is_selected_before_either_engine_starts(monkeypatch, tmp_path, engine, allow_install):
    """Before the Chromium early return as well: neither engine's SDK start or installer runs first. A local Node is
    selected at once; only a missing one is prepared, beside the calls as a browser is (R2: the inline ~50 MB download
    sat outside ``_install_beside_calls``), and a refused preparation starts no engine on the SDK's own Node."""
    from ouroboros import claudexor_runtime, node_runtime

    monkeypatch.setitem(sys.modules, "playwright", types.SimpleNamespace(__file__=str(tmp_path / "__init__.py")))
    order, beside = [], []
    monkeypatch.setattr(node_runtime, "select_playwright_node",
                        lambda **kwargs: order.append(("node", kwargs.get("allow_install", False))) or "/managed/node")
    monkeypatch.setattr(browser_mod, "_pinned_chromium", lambda **kwargs: order.append("chromium") or "/cft")
    monkeypatch.setattr(browser_mod, "_prepare_webkit", lambda allowed: order.append(("webkit", allowed)))
    real_beside = browser_mod._install_beside_calls

    def beside_calls(key, what, install, hint=""):
        beside.append(key)
        assert key == "pinned-node", f"an engine install was started: {key}"  # never an installer from this test
        return real_beside(key, what, install, hint)

    monkeypatch.setattr(browser_mod, "_install_beside_calls", beside_calls)
    browser_mod._ensure_playwright_installed(engine=engine, allow_install=allow_install)
    assert order[0] == ("node", False) and "pinned-node" not in beside  # local: no preparation

    def local_missing(**kwargs):
        if not kwargs.get("allow_install"):
            raise claudexor_runtime.ClaudexorRuntimeError("runtime_node_unavailable", "Node 24.22.3 is not prepared yet")
        order.append(("node", True))
        return "/managed/node"

    order.clear()
    monkeypatch.setattr(node_runtime, "select_playwright_node", local_missing)
    if allow_install:
        browser_mod._ensure_playwright_installed(engine=engine, allow_install=True)
        assert order[0] == ("node", True) and beside == ["pinned-node"]  # prepared beside the calls, then the engine
    else:
        with pytest.raises(RuntimeError, match="reviewed Node for Playwright's driver.*PLAYWRIGHT_NODEJS_PATH"):
            browser_mod._ensure_playwright_installed(engine=engine, allow_install=False)  # read-only: never prepares
        assert order == [] and beside == []

    def unavailable(**kwargs):
        raise claudexor_runtime.ClaudexorRuntimeError("runtime_node_unavailable", "the reviewed Node 24.22.3 is not installed here")

    order.clear()
    monkeypatch.setattr(node_runtime, "select_playwright_node", unavailable)
    with pytest.raises(RuntimeError, match="reviewed Node for Playwright's driver.*PLAYWRIGHT_NODEJS_PATH") as plain:
        browser_mod._ensure_playwright_installed(engine=engine, allow_install=allow_install)
    assert order == [] and not isinstance(plain.value, chromium_runtime.ChromiumRefusal)  # no engine on the SDK's Node

    def another_process_installs(**kwargs):  # R7 (Fable): the install lock is held past its 4 s wait
        if not kwargs.get("allow_install"):
            raise claudexor_runtime.ClaudexorRuntimeError("runtime_node_unavailable", "Node 24.22.3 is not prepared yet")
        raise claudexor_runtime.ClaudexorRuntimeError("runtime_install_in_progress",
                                                      "another process is installing the managed runtime")

    monkeypatch.setattr(node_runtime, "select_playwright_node", another_process_installs)
    beside.clear()
    if allow_install:  # the typed preparing outcome a browser install gives, not "set PLAYWRIGHT_NODEJS_PATH"
        with pytest.raises(chromium_runtime.ChromiumRefusal) as preparing:
            browser_mod._ensure_playwright_installed(engine=engine, allow_install=True)
        assert preparing.value.code == chromium_runtime.PREPARING and beside == ["pinned-node"]
        assert "PLAYWRIGHT_NODEJS_PATH" not in preparing.value.tool_text()
    assert order == []


class TestSetPlaywrightBrowsersPathIfBundled:
    """_set_playwright_browsers_path_if_bundled: sets env var when a bundled engine is found."""

    @pytest.fixture(autouse=True)
    def _module_state_ends_with_the_test(self, monkeypatch):
        """The function assigns the module's own path state; left behind, it changed what later tests installed.
        Each test starts unset (a `0` this module's import chose is not an explicit one) and, on a packaged Windows
        interpreter, without that installation's own browsers; the Windows overlay tests bring the real lookup back."""
        import ouroboros.tools.browser as bmod
        monkeypatch.setattr(bmod, "_playwright_managed_path", None)
        monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
        monkeypatch.setattr(bmod, "_embedded_windows_browsers_root", lambda: None)

    def test_no_op_when_env_already_set(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "/some/custom/path")
        import ouroboros.tools.browser as bmod
        monkeypatch.setattr(bmod.sys, "platform", "darwin", raising=False)
        # Should not overwrite existing env var
        bmod._set_playwright_browsers_path_if_bundled()
        import os
        assert os.environ["PLAYWRIGHT_BROWSERS_PATH"] == "/some/custom/path"

    def test_stale_playwright_chromium_is_not_a_bundled_browser(self, monkeypatch, tmp_path):
        import os
        monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
        import ouroboros.tools.browser as bmod
        local_browsers = tmp_path / "driver" / "package" / ".local-browsers"
        pin = chromium_runtime.host_pin()
        exe = local_browsers / "chromium_headless_shell-9999" / pin.folder / pin.executable
        exe.parent.mkdir(parents=True)
        exe.write_text("stub", encoding="utf-8")
        fake_pw = types.SimpleNamespace(__file__=str(tmp_path / "__init__.py"))
        monkeypatch.setitem(sys.modules, "playwright", fake_pw)
        bmod._set_playwright_browsers_path_if_bundled()
        assert "PLAYWRIGHT_BROWSERS_PATH" not in os.environ

    def test_sets_zero_when_the_pinned_chromium_is_bundled(self, monkeypatch, tmp_path):
        import os
        monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
        import ouroboros.tools.browser as bmod
        _pinned_layout(tmp_path / "driver" / "package" / ".local-browsers")
        fake_pw = types.SimpleNamespace(__file__=str(tmp_path / "__init__.py"))
        monkeypatch.setitem(sys.modules, "playwright", fake_pw)
        bmod._set_playwright_browsers_path_if_bundled()
        assert os.environ.get("PLAYWRIGHT_BROWSERS_PATH") == "0"

    def test_no_change_when_no_matching_chromium(self, monkeypatch, tmp_path):
        import os
        monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
        import ouroboros.tools.browser as bmod
        monkeypatch.setattr(bmod.sys, "platform", "darwin", raising=False)
        local_browsers = tmp_path / "driver" / "package" / ".local-browsers"
        local_browsers.mkdir(parents=True)
        fake_pw = types.SimpleNamespace(__file__=str(tmp_path / "__init__.py"))
        monkeypatch.setitem(sys.modules, "playwright", fake_pw)
        bmod._set_playwright_browsers_path_if_bundled()
        assert "PLAYWRIGHT_BROWSERS_PATH" not in os.environ

    def test_import_default_does_not_guess_a_webkit_build_or_start_its_driver(self, monkeypatch, tmp_path):
        import os
        monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
        import ouroboros.tools.browser as bmod
        local_browsers = tmp_path / "driver" / "package" / ".local-browsers"
        exe = local_browsers / "webkit-9999" / "pw_run.sh"
        exe.parent.mkdir(parents=True)
        exe.write_text("stub", encoding="utf-8")
        fake_pw = types.SimpleNamespace(__file__=str(tmp_path / "__init__.py"))
        monkeypatch.setitem(sys.modules, "playwright", fake_pw)
        monkeypatch.setattr(bmod, "_sdk_webkit_executable", lambda: pytest.fail("eager SDK probe"))
        bmod._set_playwright_browsers_path_if_bundled()
        assert "PLAYWRIGHT_BROWSERS_PATH" not in os.environ

    def test_a_removed_playwright_that_left_its_folder_has_no_browsers_and_never_breaks_the_import(self, monkeypatch, tmp_path):
        import os
        (tmp_path / "playwright" / "driver").mkdir(parents=True)  # a namespace package: importable, without a file
        monkeypatch.setitem(sys.modules, "playwright", None)
        monkeypatch.delitem(sys.modules, "playwright")
        monkeypatch.setattr(sys, "path", [str(tmp_path)])
        monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
        assert chromium_runtime.browsers_root("0") is None and sys.modules["playwright"].__file__ is None
        browser_mod._set_playwright_browsers_path_if_bundled()
        assert "PLAYWRIGHT_BROWSERS_PATH" not in os.environ

    @pytest.mark.parametrize("allow_install", [False, True])
    def test_at_first_use_a_removed_playwrights_folder_is_no_installed_sdk(self, monkeypatch, tmp_path, allow_install):
        """The folder a removed SDK left imports as a namespace: first use installs the package (a read-only actor
        refuses) and drops that namespace, so the next import finds the package and not the folder."""
        from ouroboros import deployment_policy

        leftover = types.ModuleType("playwright")  # as the import system makes it: no file, a path of folders
        leftover.__file__, leftover.__path__ = None, [str(tmp_path / "playwright")]
        monkeypatch.setitem(sys.modules, "playwright", leftover)
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: None)
        monkeypatch.setattr(browser_mod, "_pinned_chromium", lambda **_: "/pinned")
        installs = []
        monkeypatch.setattr(browser_mod, "_diagnostic_install", installs.append)
        monkeypatch.setattr(browser_mod, "_install_beside_calls", lambda key, what, install, hint="": install({}))
        if allow_install:
            assert browser_mod._ensure_playwright_installed() == "/pinned"
            assert [cmd[-1].split("==")[0] for cmd in installs] == ["playwright"]
        else:
            with pytest.raises(RuntimeError, match="Playwright is not already installed"):
                browser_mod._ensure_playwright_installed(allow_install=False)
            assert installs == []
        assert sys.modules.get("playwright") is not leftover

    def test_chromium_installs_the_pin_into_the_data_cache_when_zero_has_none(self, monkeypatch, tmp_path):
        import os

        import ouroboros.tools.browser as bmod

        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(bmod, "_playwright_managed_path", None)
        calls, installs = [], []
        monkeypatch.setattr(bmod.subprocess, "check_call", lambda cmd: calls.append(cmd))
        monkeypatch.setitem(sys.modules, "playwright",
                            types.SimpleNamespace(__file__=str(tmp_path / "playwright" / "__init__.py")))

        def install(root, pin, **_):
            installs.append(pathlib.Path(root))
            return _pinned_layout(pathlib.Path(root))

        monkeypatch.setattr(chromium_runtime, "install", install)

        executable = bmod._ensure_playwright_installed()

        cache = tmp_path / "data" / "playwright-browsers"
        assert installs == [cache] and executable == str(cache / chromium_runtime.host_pin().directory
                                                          / chromium_runtime.host_pin().executable)
        assert os.environ["PLAYWRIGHT_BROWSERS_PATH"] == "0"  # Chromium never moves Playwright's root
        assert [cmd[-3:] for cmd in calls] == [["playwright", "install-deps", "chromium"]]
        assert bmod._ensure_playwright_installed() == executable and len(installs) == 1  # found, not reinstalled

    def test_chromium_installs_into_an_operator_browsers_path(self, monkeypatch, tmp_path):
        import ouroboros.tools.browser as bmod

        operator = tmp_path / "operator-browsers"
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(operator))
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(bmod, "_playwright_managed_path", None)
        monkeypatch.setattr(bmod.subprocess, "check_call", lambda cmd: None)
        monkeypatch.setitem(sys.modules, "playwright",
                            types.SimpleNamespace(__file__=str(tmp_path / "playwright" / "__init__.py")))
        installs = []
        monkeypatch.setattr(chromium_runtime, "install",
                            lambda root, pin, **_: installs.append(pathlib.Path(root)) or _pinned_layout(pathlib.Path(root)))

        bmod._ensure_playwright_installed(engine="chromium")

        assert installs == [operator] and not (tmp_path / "data" / "playwright-browsers").exists()

    def test_a_slow_pin_install_runs_once_beside_the_calls_and_each_answers_within_its_window(self, monkeypatch, tmp_path,
                                                                                               caplog):
        import logging
        import threading

        import ouroboros.tools.browser as bmod
        from ouroboros import tool_custody
        from ouroboros.model_wait import execution_deadline_scope, monotonic_now
        from ouroboros.runtime_limits import NESTED_SETTLEMENT_MARGIN_SEC
        from ouroboros.tools.tool_result import LegacyTextResultAdapter

        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(bmod, "_playwright_managed_path", None)
        monkeypatch.setattr(bmod.subprocess, "check_call", lambda cmd: None)
        monkeypatch.setitem(sys.modules, "playwright",
                            types.SimpleNamespace(__file__=str(tmp_path / "playwright" / "__init__.py")))
        release, installs, refusals, holds = threading.Event(), [], [], []
        monkeypatch.setattr(tool_custody, "hold_invocation",
                            lambda: holds.append("held") or (lambda: holds.append("released")))

        def install(root, pin, progress=None):
            installs.append(root)
            if len(installs) == 1:
                raise RuntimeError("download failed")  # a failed install is never sticky
            progress["bytes"] = 1234
            assert release.wait(10)
            return _pinned_layout(pathlib.Path(root))

        monkeypatch.setattr(chromium_runtime, "install", install)
        with caplog.at_level(logging.WARNING, logger="ouroboros.tools.browser"), pytest.raises(
                RuntimeError, match="download failed"):
            bmod._ensure_playwright_installed()
        assert holds == ["held", "released"]
        assert any("download failed" in row.getMessage() for row in caplog.records)  # traced with or without waiters

        def call():  # today each call downloads inside itself until the outer timeout
            with execution_deadline_scope(monotonic_now() + NESTED_SETTLEMENT_MARGIN_SEC + 0.3):
                with pytest.raises(chromium_runtime.ChromiumRefusal) as refused:
                    bmod._ensure_playwright_installed()
            refusals.append(refused.value)

        callers = [threading.Thread(target=call) for _ in range(2)]
        for caller in callers:
            caller.start()
        for caller in callers:
            caller.join(5)
        assert len(installs) == 2 and len(refusals) == 2  # one download for both calls
        assert all(r.code == chromium_runtime.PREPARING and "1234 of" in str(r) for r in refusals)
        typed = LegacyTextResultAdapter.from_text("browse_page", refusals[0].tool_text())  # the refusal it is
        assert (typed.status, typed.code) == ("unavailable", "LEGACY_UNAVAILABLE")
        assert holds == ["held", "released", "held"]  # the starter's call ends with the install, not before
        release.set()
        with execution_deadline_scope(monotonic_now() + NESTED_SETTLEMENT_MARGIN_SEC + 10):
            executable = bmod._ensure_playwright_installed()  # within its window: the browser itself
        pin = chromium_runtime.host_pin()
        assert executable == str(tmp_path / "data" / "playwright-browsers" / pin.directory / pin.executable)
        for worker in [th for th in threading.enumerate() if th.name.startswith("browser-install")]:
            worker.join(5)
        assert len(installs) == 2 and holds[-1] == "released"

    def test_another_process_installing_the_pin_is_awaited_not_duplicated(self, monkeypatch, tmp_path):
        import ouroboros.tools.browser as bmod
        from ouroboros.model_wait import execution_deadline_scope, monotonic_now
        from ouroboros.platform_layer import file_lock_exclusive, file_unlock
        from ouroboros.runtime_limits import NESTED_SETTLEMENT_MARGIN_SEC

        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(bmod, "_playwright_managed_path", None)
        monkeypatch.setattr(bmod.subprocess, "check_call", lambda cmd: None)
        monkeypatch.setitem(sys.modules, "playwright",
                            types.SimpleNamespace(__file__=str(tmp_path / "playwright" / "__init__.py")))
        pin, downloads = chromium_runtime.host_pin(), []

        def install(root, pin_, progress=None):  # the real install returns a published pin before any fetch
            found = chromium_runtime.installed_executable(pathlib.Path(root), pin_)
            return found if found is not None else downloads.append(root) or _pinned_layout(pathlib.Path(root))

        monkeypatch.setattr(chromium_runtime, "install", install)
        cache = tmp_path / "data" / "playwright-browsers"
        cache.mkdir(parents=True)
        with open(cache / f".{pin.directory}.lock", "a+b") as peer:  # another worker process installs
            file_lock_exclusive(peer.fileno())
            with execution_deadline_scope(monotonic_now() + NESTED_SETTLEMENT_MARGIN_SEC + 0.3):
                with pytest.raises(chromium_runtime.ChromiumRefusal, match="another Ouroboros process"):
                    bmod._ensure_playwright_installed()
            _pinned_layout(cache)  # the peer publishes, then lets go
            file_unlock(peer.fileno())
        with execution_deadline_scope(monotonic_now() + NESTED_SETTLEMENT_MARGIN_SEC + 10):
            executable = bmod._ensure_playwright_installed()
        assert executable == str(cache / pin.directory / pin.executable) and downloads == []

    def test_an_unlockable_root_or_an_unstartable_thread_never_strands_the_install(self, monkeypatch, tmp_path):
        import threading

        import ouroboros.tools.browser as bmod
        from ouroboros import platform_layer, tool_custody

        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(bmod, "_playwright_managed_path", None)
        monkeypatch.setattr(bmod.subprocess, "check_call", lambda cmd: None)
        monkeypatch.setitem(sys.modules, "playwright",
                            types.SimpleNamespace(__file__=str(tmp_path / "playwright" / "__init__.py")))
        installs, holds = [], []
        monkeypatch.setattr(chromium_runtime, "install",
                            lambda root, pin, **_: installs.append(root) or _pinned_layout(pathlib.Path(root)))
        monkeypatch.setattr(tool_custody, "hold_invocation",
                            lambda: holds.append("held") or (lambda: holds.append("released")))

        class Unstartable(threading.Thread):
            def start(self):
                raise RuntimeError("can't start new thread")

        monkeypatch.setattr(bmod, "threading", types.SimpleNamespace(Thread=Unstartable, Lock=threading.Lock))
        with pytest.raises(RuntimeError, match="start new thread"):
            bmod._ensure_playwright_installed()
        assert holds == ["held", "released"] and not bmod._installs  # nothing for later calls to wait on
        monkeypatch.setattr(bmod, "threading", threading)

        def no_locks(_fd):  # a filesystem without locks installs unlocked, as before the lock existed
            raise OSError(45, "Operation not supported")

        monkeypatch.setattr(platform_layer, "file_lock_exclusive", no_locks)
        pin = chromium_runtime.host_pin()
        executable = bmod._ensure_playwright_installed()
        assert executable == str(tmp_path / "data" / "playwright-browsers" / pin.directory / pin.executable)
        assert len(installs) == 1

    def test_readonly_chromium_without_the_pin_refuses_without_installing(self, monkeypatch, tmp_path):
        import ouroboros.tools.browser as bmod

        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(bmod, "_playwright_managed_path", None)
        calls = []
        monkeypatch.setattr(bmod.subprocess, "check_call", lambda cmd: calls.append(cmd))
        stale = tmp_path / "playwright" / "driver" / "package" / ".local-browsers" / "chromium_headless_shell-1234"
        stale.mkdir(parents=True)  # an older Playwright Chromium is present and must not be used
        monkeypatch.setitem(sys.modules, "playwright",
                            types.SimpleNamespace(__file__=str(tmp_path / "playwright" / "__init__.py")))
        monkeypatch.setattr(chromium_runtime, "install", lambda *a, **k: pytest.fail("read-only actor installed"))

        with pytest.raises(chromium_runtime.ChromiumRefusal) as refused:
            bmod._ensure_playwright_installed(engine="chromium", allow_install=False)

        assert refused.value.code == chromium_runtime.UNAVAILABLE and "read-only" in str(refused.value)
        assert calls == [] and not (tmp_path / "data" / "playwright-browsers").exists()

    @pytest.mark.parametrize("allow_install", [False, True])
    def test_exact_chromium_in_embedded_windows_sdk_survives_user_overlay(self, monkeypatch, tmp_path, allow_install):
        from ouroboros import node_runtime

        executable = tmp_path / "python-standalone" / "python.exe"
        embedded = executable.parent / "Lib" / "site-packages" / "playwright" / "driver" / "package" / ".local-browsers"
        user = tmp_path / "python-userbase" / "site-packages" / "playwright"
        monkeypatch.setitem(sys.modules, "playwright", types.SimpleNamespace(__file__=str(user / "__init__.py")))
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(browser_mod, "sys", types.SimpleNamespace(platform="win32", executable=str(executable)))
        monkeypatch.setattr(browser_mod, "_embedded_windows_browsers_root", _embedded_windows_root)
        monkeypatch.setattr(chromium_runtime, "host_pin", lambda: chromium_runtime.PINS["win64"])
        bundle = _pinned_layout(embedded)
        monkeypatch.setattr(node_runtime, "select_playwright_node", lambda: "/approved/node")
        monkeypatch.setattr(browser_mod, "_install_beside_calls", lambda *a, **k: pytest.fail("no install needed"))
        assert browser_mod._ensure_playwright_installed(allow_install=allow_install) == str(bundle)
        assert not (tmp_path / "data").exists()

    def test_foreign_embedded_pin_never_blocks_an_operator_install(self, monkeypatch, tmp_path):
        from ouroboros import node_runtime

        pin = chromium_runtime.PINS["win64"]
        executable = tmp_path / "python-standalone" / "python.exe"
        embedded = executable.parent / "Lib" / "site-packages" / "playwright" / "driver" / "package" / ".local-browsers"
        monkeypatch.setattr(chromium_runtime, "host_pin", lambda: pin)
        _pinned_layout(embedded, {**pin.receipt(), "version": "150.0.0.0"})
        user = tmp_path / "python-userbase" / "site-packages" / "playwright"
        monkeypatch.setitem(sys.modules, "playwright", types.SimpleNamespace(__file__=str(user / "__init__.py")))
        operator = tmp_path / "operator"
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(operator))
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(browser_mod, "sys", types.SimpleNamespace(platform="win32", executable=str(executable)))
        monkeypatch.setattr(browser_mod, "_embedded_windows_browsers_root", _embedded_windows_root)
        monkeypatch.setattr(node_runtime, "select_playwright_node", lambda: "/approved/node")
        monkeypatch.setattr(browser_mod, "_repair_host_dependencies", lambda *_: None)
        monkeypatch.setattr(browser_mod, "_install_beside_calls", lambda key, what, install, hint="": install({}))
        monkeypatch.setattr(chromium_runtime, "install", lambda root, pin, **_: _pinned_layout(root))
        with pytest.raises(chromium_runtime.ChromiumRefusal, match="may not install"):
            browser_mod._ensure_playwright_installed(allow_install=False)
        assert browser_mod._ensure_playwright_installed() == str(operator / pin.directory / pin.executable)

    @pytest.mark.parametrize("name", ["webkit-2388/Playwright.exe", "webkit_mac14-arm64_special-2251/pw_run.sh"])
    @pytest.mark.parametrize("mode", ["read-hit", "read-miss", "install", "install-missing"])
    def test_cold_webkit_resolves_exact_build_before_selecting_root(self, monkeypatch, tmp_path, name, mode):
        from ouroboros import node_runtime

        local = tmp_path / "playwright" / "driver" / "package" / ".local-browsers"
        chromium = _pinned_layout(local)
        stale = local / "webkit-2336" / pathlib.Path(name).name
        stale.parent.mkdir()
        stale.touch()
        data = tmp_path / "data"
        target = data / "playwright-browsers" / name
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
        monkeypatch.setitem(sys.modules, "playwright", types.SimpleNamespace(__file__=str(tmp_path / "playwright" / "__init__.py")))
        monkeypatch.setattr(node_runtime, "select_playwright_node", lambda: "/approved/node")
        calls, probes = [], []
        def probe():
            probes.append(os.environ["PLAYWRIGHT_BROWSERS_PATH"])
            return local / name
        def check_call(cmd, *, env, **_):
            calls.append((cmd[-3:], env["PLAYWRIGHT_BROWSERS_PATH"]))
            if cmd[-2] == "install" and mode == "install":
                target.parent.mkdir(parents=True)
                target.touch()

        monkeypatch.setattr(browser_mod, "_sdk_webkit_executable", probe)
        monkeypatch.setattr(browser_mod.subprocess, "check_call", check_call)
        monkeypatch.setattr(browser_mod, "_install_beside_calls", lambda key, what, install, hint="": install({}))
        if mode == "read-hit":
            target.parent.mkdir(parents=True)
            target.touch()
        if mode == "read-miss":
            with pytest.raises(RuntimeError, match="local_readonly_subagent"):
                browser_mod._ensure_playwright_installed(engine="webkit", allow_install=False)
            assert not data.exists()
        elif mode == "install-missing":
            with pytest.raises(RuntimeError, match="after installation"):
                browser_mod._ensure_playwright_installed(engine="webkit")
        else:
            assert browser_mod._ensure_playwright_installed(engine="webkit", allow_install=mode == "install") is None
            assert os.environ["PLAYWRIGHT_BROWSERS_PATH"] == str(target.parents[1])
        assert probes == ["0"] and not (local / name).exists()
        assert browser_mod._ensure_playwright_installed(allow_install=False) == str(chromium)
        assert calls == ([(["playwright", action, "webkit"], str(target.parents[1]))
                           for action in ("install-deps", "install")] if mode.startswith("install") else [])

    @pytest.mark.skipif(sys.platform == "win32", reason="a macOS bundle's symbolic links")
    @pytest.mark.parametrize("where", ["resources", "frameworks", "data", "stale"])
    @pytest.mark.parametrize("configured", ["0", "managed"])
    def test_macos_bundle_whose_driver_lives_in_resources_finds_its_exact_webkit(self, monkeypatch, tmp_path, where, configured):
        frameworks, resources = (tmp_path / "Contents" / side / "site-packages" / "playwright" / "driver" / "package"
                                 for side in ("Frameworks", "Resources"))
        for package in (frameworks, resources):  # PyInstaller: the folder twice, the files once, a dotted name linked
            (package / "__dot__local-browsers").mkdir(parents=True)
            (package / ".local-browsers").symlink_to("__dot__local-browsers")
        for name in ("cli.js", "browsers.json"):
            (resources / name).write_text(name, encoding="utf-8")
            (frameworks / name).symlink_to(resources / name)
        local, own, data = frameworks / ".local-browsers", resources / ".local-browsers", tmp_path / "data"
        exact = pathlib.Path("webkit-2388/pw_run.sh")
        present = {"resources": own, "frameworks": local, "data": data / "playwright-browsers", "stale": None}[where]
        for root, build in ((own, "webkit-2336/pw_run.sh"), (local, "webkit-2336/pw_run.sh"), (present, exact)):
            if root is not None:
                (root / build).parent.mkdir(parents=True)
                (root / build).touch()
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
        monkeypatch.setitem(sys.modules, "playwright",
                            types.SimpleNamespace(__file__=str(frameworks.parents[1] / "__init__.py")))
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
        if configured == "managed":  # the default this module set when the bundle carries the pinned Chromium
            browser_mod._set_managed_browser_path("0")
        monkeypatch.setattr(browser_mod, "_default_browsers_cache", lambda: tmp_path / "default")
        # the SDK's answer: its own folder is beside the real cli.js, an explicit directory is taken as given
        monkeypatch.setattr(browser_mod, "_sdk_webkit_executable", lambda: (
            own if os.environ["PLAYWRIGHT_BROWSERS_PATH"] == "0" else pathlib.Path(os.environ["PLAYWRIGHT_BROWSERS_PATH"])) / exact)
        monkeypatch.setattr(browser_mod, "_install_beside_calls", lambda *a, **k: pytest.fail("a read-only lookup"))
        if where == "stale":
            with pytest.raises(RuntimeError, match="not already installed"):
                browser_mod._ensure_playwright_installed(engine="webkit", allow_install=False)
            assert os.environ["PLAYWRIGHT_BROWSERS_PATH"] == "0" and not data.exists()
            return
        for _again in range(2):  # the second call starts from the directory the first one chose
            assert browser_mod._ensure_playwright_installed(engine="webkit", allow_install=False) is None
            assert os.environ["PLAYWRIGHT_BROWSERS_PATH"] == ("0" if where == "resources" else str(present))
            assert browser_mod._sdk_webkit_executable().is_file()  # what the driver will start

    @pytest.mark.parametrize("configured", [None, "0"])
    @pytest.mark.parametrize("embedded_build", ["webkit-2388", "webkit-2336"])
    def test_exact_webkit_in_embedded_windows_sdk_survives_user_overlay(self, monkeypatch, tmp_path, configured, embedded_build):
        executable = tmp_path / "python-standalone" / "python.exe"
        embedded = executable.parent / "Lib" / "site-packages" / "playwright" / "driver" / "package" / ".local-browsers"
        (embedded / embedded_build).mkdir(parents=True)
        (embedded / embedded_build / "Playwright.exe").touch()
        user = tmp_path / "python-userbase" / "site-packages" / "playwright"
        own, default, data = user / "driver" / "package" / ".local-browsers", tmp_path / "default", tmp_path / "data"
        monkeypatch.setitem(sys.modules, "playwright", types.SimpleNamespace(__file__=str(user / "__init__.py")))
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
        if configured is None:
            monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH")
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
        monkeypatch.setattr(browser_mod, "sys", types.SimpleNamespace(platform="win32", executable=str(executable)))
        monkeypatch.setattr(browser_mod, "_embedded_windows_browsers_root", _embedded_windows_root)
        monkeypatch.setattr(browser_mod, "_default_browsers_cache", lambda: default)

        def probe():
            path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "")
            return (own if path == "0" else pathlib.Path(path) if path else default) / "webkit-2388" / "Playwright.exe"

        monkeypatch.setattr(browser_mod, "_sdk_webkit_executable", probe)
        monkeypatch.setattr(browser_mod, "_install_beside_calls", lambda *a, **k: pytest.fail("no install needed"))
        if embedded_build == "webkit-2388":
            for allow_install in (False, True):
                browser_mod._ensure_playwright_installed(engine="webkit", allow_install=allow_install)
                assert os.environ["PLAYWRIGHT_BROWSERS_PATH"] == str(embedded) and probe().is_file()
        else:  # the older package's build is another revision, so it is not this SDK's WebKit
            with pytest.raises(RuntimeError, match="not already installed"):
                browser_mod._ensure_playwright_installed(engine="webkit", allow_install=False)
            assert os.environ.get("PLAYWRIGHT_BROWSERS_PATH") == configured
        assert not data.exists()

    def test_exact_webkit_in_an_operator_path_does_not_consider_other_roots(self, monkeypatch, tmp_path):
        local = tmp_path / "package"
        operator = tmp_path / "operator"
        name = pathlib.Path("webkit-2388/Playwright.exe")
        (local / name).parent.mkdir(parents=True)
        (local / name).touch()
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(operator))
        monkeypatch.setattr(chromium_runtime, "browsers_root", lambda value: local)
        monkeypatch.setattr(browser_mod, "_sdk_webkit_executable", lambda: operator / name)
        assert browser_mod._webkit_location(tmp_path) == (None, operator, name)
        (operator / name).parent.mkdir(parents=True)
        (operator / name).touch()
        assert browser_mod._webkit_location(tmp_path) == (operator, operator, name)

    def test_webkit_layout_cache_survives_root_change_but_not_sdk_change(self, monkeypatch, tmp_path):
        local = tmp_path / "package" / ".local-browsers"
        metadata = local.parent / "browsers.json"
        metadata.parent.mkdir()
        metadata.write_text("SDK-v1", encoding="utf-8")
        first, second = tmp_path / "first", tmp_path / "second"
        build = pathlib.Path("webkit-2388/Playwright.exe")
        (first / build).parent.mkdir(parents=True)
        (first / build).touch()
        calls = []

        def probe():
            calls.append(metadata.read_text(encoding="utf-8"))
            return pathlib.Path(os.environ["PLAYWRIGHT_BROWSERS_PATH"]) / build

        monkeypatch.setattr(chromium_runtime, "browsers_root", lambda value: local)
        monkeypatch.setattr(browser_mod, "_sdk_webkit_executable", probe)
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(first))
        assert browser_mod._webkit_location(tmp_path)[0] == first
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(second))
        assert browser_mod._webkit_location(tmp_path)[0] is None
        assert calls == ["SDK-v1"]  # same SDK layout, presence is checked again at the new root
        metadata.write_text("SDK-v2", encoding="utf-8")
        assert browser_mod._webkit_location(tmp_path)[0] is None
        assert calls == ["SDK-v1", "SDK-v2"]

    def test_frozen_missing_bundled_engine_installs_with_embedded_python(self, monkeypatch, tmp_path):
        from ouroboros import node_runtime
        from ouroboros.platform_layer import embedded_python_candidates

        embedded = embedded_python_candidates(tmp_path)[0]
        embedded.parent.mkdir(parents=True)
        embedded.touch()
        local = tmp_path / "playwright" / "driver" / "package" / ".local-browsers"
        build = pathlib.Path("webkit-2388/Playwright.exe")
        target = tmp_path / "data" / "playwright-browsers"
        calls = []
        def check_call(cmd, *, env, **_):
            calls.append(cmd)
            assert env["PLAYWRIGHT_BROWSERS_PATH"] == str(target)
            if cmd[-2] == "install":
                (target / build).parent.mkdir(parents=True)
                (target / build).touch()

        monkeypatch.setattr(browser_mod, "sys", types.SimpleNamespace(frozen=True, _MEIPASS=str(tmp_path),
                                                                     executable=sys.executable, platform=sys.platform))
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "0")
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setitem(sys.modules, "playwright", types.SimpleNamespace(__file__=str(tmp_path / "playwright" / "__init__.py")))
        monkeypatch.setattr(node_runtime, "select_playwright_node", lambda: "/approved/node")
        monkeypatch.setattr(browser_mod, "_sdk_webkit_executable", lambda: local / build)
        monkeypatch.setattr(browser_mod.subprocess, "check_call", check_call)
        monkeypatch.setattr(browser_mod, "_install_beside_calls", lambda key, what, install, hint="": install({}))
        browser_mod._ensure_playwright_installed(engine="webkit")
        assert calls[-1] == [str(embedded), "-m", "playwright", "install", "webkit"]
        assert not local.exists()

    def test_a_frozen_app_names_the_default_cache_its_exact_webkit_was_found_in(self, monkeypatch, tmp_path):
        """Unset is `0` to a frozen app's SDK, not the user's default cache: a WebKit found only there is named."""
        from ouroboros import node_runtime

        local = tmp_path / "playwright" / "driver" / "package" / ".local-browsers"
        default, build = tmp_path / "default", pathlib.Path("webkit-2388/pw_run.sh")
        (default / build).parent.mkdir(parents=True)
        (default / build).touch()
        monkeypatch.setattr(browser_mod, "sys", types.SimpleNamespace(frozen=True, executable=sys.executable,
                                                                     platform=sys.platform))
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setitem(sys.modules, "playwright", types.SimpleNamespace(__file__=str(local.parents[2] / "__init__.py")))
        monkeypatch.setattr(node_runtime, "select_playwright_node", lambda: "/approved/node")
        monkeypatch.setattr(browser_mod, "_default_browsers_cache", lambda: default)
        monkeypatch.setattr(browser_mod, "_sdk_webkit_executable", lambda: local / build)  # the SDK's answer for `0`
        monkeypatch.setattr(browser_mod, "_install_beside_calls", lambda *a, **k: pytest.fail("a read-only lookup"))
        assert browser_mod._ensure_playwright_installed(engine="webkit", allow_install=False) is None
        assert os.environ["PLAYWRIGHT_BROWSERS_PATH"] == str(default) and not (tmp_path / "data").exists()


@pytest.mark.parametrize("platform,expected", [("win32", "playwright==1.66.1"), ("darwin", "playwright==1.62.0"),
                                               ("linux", "playwright==1.62.0")])
def test_lazy_playwright_pip_uses_platform_lock(monkeypatch, platform, expected):
    from ouroboros import deployment_policy, node_runtime
    from packaging import markers

    environment = {**markers.default_environment(), "sys_platform": platform}
    monkeypatch.setattr(markers, "default_environment", lambda: environment)
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: None)
    monkeypatch.setattr(node_runtime, "select_playwright_node", lambda: "/approved/node")
    monkeypatch.setattr(browser_mod, "_pinned_chromium", lambda **_: "/already-installed")
    calls = []
    monkeypatch.setattr(browser_mod, "_diagnostic_install", calls.append)
    monkeypatch.setattr(browser_mod, "_install_beside_calls", lambda key, what, install, hint="": install({}))
    assert browser_mod._ensure_playwright_installed() == "/already-installed"
    assert len(calls) == 1 and calls[0][-1] == expected
    calls.clear()
    with pytest.raises(RuntimeError, match="local_readonly_subagent"):
        browser_mod._ensure_playwright_installed(allow_install=False)
    assert calls == []


class TestCleanupBrowser:
    """cleanup_browser should null out all browser_state references."""

    def test_cleanup_replaces_the_generation_and_nulls_the_retired_one(self):
        from ouroboros.tools.registry import BrowserState

        retired = BrowserState()
        ctx = types.SimpleNamespace(browser_state=retired)
        cleanup_browser(ctx)
        # The shared slot holds a FRESH generation; the retired one is inert.
        assert ctx.browser_state is not retired
        assert ctx.browser_state.page is None
        assert retired.page is None and retired.browser is None
        assert retired.pw_instance is None

    def test_cleanup_closes_in_order_on_the_generation_loop_from_any_thread(self):
        # Playwright belongs to the generation's own loop: a cleanup called from
        # any thread (here a worker) closes there, in order, then stops the loop.
        import asyncio
        import threading

        calls = []
        threads = set()

        def _mark(name):
            async def _inner():
                threads.add(threading.get_ident())
                calls.append(name)
            return _inner

        from ouroboros.tools.registry import BrowserState

        retired = BrowserState()
        run_on(retired, asyncio.sleep(0))  # its session loop holds the handles below
        loop_thread = retired._owner._thread
        retired.page = types.SimpleNamespace(close=_mark("page"))
        retired._browser_context = types.SimpleNamespace(close=_mark("context"))
        retired.browser = types.SimpleNamespace(close=_mark("browser"))
        retired.pw_instance = types.SimpleNamespace(stop=_mark("playwright"))
        worker = threading.Thread(target=cleanup_browser_handles, args=(retired,))
        worker.start()
        worker.join()
        assert calls == ["page", "context", "browser", "playwright"]
        # Every close ran on the generation's loop, not on the calling worker.
        assert threads == {loop_thread.ident} and loop_thread.ident != worker.ident
        assert retired._cleanup_done and not loop_thread.is_alive()
        # Idempotence: the retired generation was cleared while closing, so a
        # second sweep closes nothing twice.
        cleanup_browser_handles(retired)
        assert calls == ["page", "context", "browser", "playwright"]


class TestRetiredGenerationBacklog:
    def test_backlog_cap_refuses_a_new_session(self, monkeypatch):
        """In-process bound (post-merge audit): with the cap's worth of
        abandoned-but-unclosed generations, opening ANOTHER session is a typed
        refusal instead of unbounded Chromium accumulation; closing one frees
        capacity."""
        from ouroboros.tools import browser as browser_mod
        from ouroboros.tools.registry import BrowserState

        import asyncio

        monkeypatch.setattr(browser_mod, "_ensure_playwright_installed",
                            lambda *a, **k: None)
        hung = []
        for _ in range(browser_mod._RETIRED_GENERATIONS_MAX):
            g = BrowserState()
            run_on(g, asyncio.sleep(0))  # a live session loop holding a driver
            g.pw_instance = types.SimpleNamespace(stop=coro(lambda: None))
            hung.append(g)
        ctx = types.SimpleNamespace(browser_state=BrowserState(),
                                    _retired_browser_generations=list(hung))
        try:
            with pytest.raises(RuntimeError) as err:
                browser_mod._ensure_browser(ctx)
            assert "BROWSER_BACKLOG_RETIRED_SESSIONS" in str(err.value)
            assert getattr(ctx.browser_state, "_owner", None) is None  # the refusal started no loop
            # One hung generation SETTLES (cleanup stamps _cleanup_done after its
            # closes ran): the prune frees capacity — asserted directly on the
            # prune seam so this default-lane test never launches real Playwright.
            browser_mod.cleanup_browser_handles(hung[0])
            assert len(browser_mod._live_retired_generations(ctx)) \
                == browser_mod._RETIRED_GENERATIONS_MAX - 1
            # A close that HANGS mid-way keeps its generation counted: nulled
            # fields alone are not settlement (sol MAJOR-3).
            half = types.SimpleNamespace(pw_instance=None, _cleanup_done=False)
            ctx._retired_browser_generations.append(half)
            assert half in browser_mod._live_retired_generations(ctx)
        finally:
            close_generations(*hung)

    def test_detach_registers_the_retired_generation(self):
        from ouroboros.tools import browser as browser_mod
        from ouroboros.tools.registry import BrowserState

        first = BrowserState()
        ctx = types.SimpleNamespace(browser_state=first)
        retired, fresh = browser_mod._detach_browser(ctx)
        assert retired is first
        assert ctx.browser_state is fresh and fresh is not first
        assert ctx._retired_browser_generations == [first]
        # A retired page starts nothing new between calls (its request guard reads this).
        assert first._retired and not getattr(fresh, "_retired", False)


class TestReplacementGenerationGuard:
    def test_late_exception_closes_only_the_call_generation(self, monkeypatch):
        """sol MAJOR pin: a call whose generation was retired mid-flight closes
        ITS OWN state on its own thread and never touches the replacement."""
        from ouroboros.tools import browser as browser_mod
        from ouroboros.tools.registry import BrowserState

        import asyncio

        closed = []
        mine = BrowserState()
        run_on(mine, asyncio.sleep(0))  # the call's session loop
        mine.pw_instance = types.SimpleNamespace(stop=coro(lambda: closed.append("mine")))
        replacement = BrowserState()
        replacement.pw_instance = types.SimpleNamespace(
            stop=coro(lambda: closed.append("replacement")))
        ctx = types.SimpleNamespace(browser_state=mine, task_constraint=None)

        def _ensure_and_retire(c, engine="chromium", device=""):
            # Simulate the timeout detach landing mid-call: the shared slot
            # now holds the NEXT command's generation.
            c.browser_state = replacement
            raise RuntimeError("boom after retirement")

        monkeypatch.setattr(browser_mod, "_ensure_browser", _ensure_and_retire)
        monkeypatch.setattr(browser_mod, "_readonly_subagent", lambda c: False)
        out = browser_mod._browse_page(ctx, "https://example.com")
        assert "BROWSER_SESSION_RETIRED" in out
        assert closed == ["mine"] and mine._cleanup_done
        assert replacement.pw_instance is not None


class TestMidEnsureRetirement:
    def test_call_works_with_the_generation_that_owns_its_page(self, monkeypatch):
        """sol delta finding: a timeout retirement DURING _ensure_browser must
        not rebind the call onto the replacement — the call's generation is the
        tuple _ensure_browser returns, and the screenshot lands there."""
        from ouroboros.tools import browser as browser_mod
        from ouroboros.tools.registry import BrowserState

        own = BrowserState()
        replacement = BrowserState()
        page = types.SimpleNamespace(set_default_timeout=lambda ms: None,
                                     goto=coro(lambda *a, **k: None))
        ctx = types.SimpleNamespace(browser_state=own, task_constraint=None)

        def _ensure_and_retire(c, engine="chromium", device=""):
            c.browser_state = replacement  # the mid-ensure timeout detach
            return page, own               # the call's OWN generation

        received = []
        monkeypatch.setattr(browser_mod, "_ensure_browser", _ensure_and_retire)
        monkeypatch.setattr(browser_mod, "_readonly_subagent", lambda c: False)
        monkeypatch.setattr(browser_mod, "_page_output", coro(lambda p, output: "ok"))
        monkeypatch.setattr(
            browser_mod, "_compose_output",
            lambda c, bs, output, payload: received.append(bs) or payload)
        try:
            out = browser_mod._browse_page(ctx, "https://example.com")
        finally:
            close_generations(own)
        assert out == "ok"
        assert received == [own]  # never the replacement


class TestGenerationExpectation:
    def test_ensure_refuses_when_the_pinned_generation_was_replaced(self):
        """The check-then-run window (sol delta 3): _ensure_browser re-checks
        the wrapper's pinned expectation at the exact capture point, so a call
        whose timeout retired it during the pre-tool safety check refuses
        instead of building a session in the replacement."""
        from ouroboros.tools import browser as browser_mod
        from ouroboros.tools.registry import BrowserState

        pinned, replacement = BrowserState(), BrowserState()
        ctx = types.SimpleNamespace(browser_state=replacement)
        with browser_mod.browser_call_scope(ctx, pinned):
            with pytest.raises(RuntimeError) as err:
                browser_mod._ensure_browser(ctx)
        assert "BROWSER_SESSION_RETIRED" in str(err.value)
        assert replacement.pw_instance is None  # untouched

    def test_legitimate_ensure_replacement_failure_is_not_a_false_retired(self, monkeypatch):
        """sol delta 3: _ensure_browser legitimately replaced the generation
        (engine change) and THEN failed — the guard sees the slot matching the
        pinned expectation and treats it as an ordinary error, never RETIRED."""
        from ouroboros.tools import browser as browser_mod
        from ouroboros.tools.registry import BrowserState

        own = BrowserState()
        ctx = types.SimpleNamespace(browser_state=own, task_constraint=None)

        def _replace_legitimately_and_fail(c, engine="chromium", device=""):
            _retired, fresh = browser_mod._detach_browser(c)
            browser_mod._browser_call.get().generation = fresh
            raise RuntimeError("recreate failed")

        monkeypatch.setattr(browser_mod, "_ensure_browser", _replace_legitimately_and_fail)
        monkeypatch.setattr(browser_mod, "_readonly_subagent", lambda c: False)
        monkeypatch.setattr(browser_mod, "_is_infrastructure_error", lambda c: False)
        with pytest.raises(RuntimeError) as err:
            browser_mod._browse_page(ctx, "https://example.com")
        assert "recreate failed" in str(err.value)
