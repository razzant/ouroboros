"""Disposable Windows x64 ONLY: published shell -> source handoff -> real tool calls.

Run only from the qualification workflow. Never upload the profile, settings or logs;
the public artifact is the bounded JSON receipt written at the end. This observes the
published launcher handoff and matching browser PIDs in agent_stdout.log. It does not
observe the internal diagnostics descriptor, the Update button or tray Quit.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SEED_SHA = "44fa42539058f1c80a62204feadeb36ab1c6ffd0"
PRODUCT_COMMIT = "0c4e88bcaa05fd8ec05f6492d80c47427f25b66d"
PRODUCT_TREE = "82f6b04bebd8effe3fecda5e726c4516dff048bb"
QUAL_FILES = {".github/workflows/qual-windows-launcher-1653.yml",
              "scripts/browser_click_smoke.py", "scripts/qualify_windows_launcher.py"}
DEBUG_PID = re.compile(r"pw:browser\s+<launched>\s+pid=(\d+)\b")
PREPARING_NOTE = "⚠️ BROWSER_PREPARING:"
TASK_ID = re.compile(r"[0-9a-f]{16}")  # the normal POST /api/tasks generates this ID
TASK_STATES = {"requested", "scheduled", "running", "interrupted"}
TERMINAL_STATES = {"completed", "failed", "cancelled", "rejected_duplicate"}
# Playwright v1.65.2: browsers.json (revision 2388, no Windows override) and
# packages/playwright-core/src/server/registry/index.ts (WebKit win-x64 executable).
WEBKIT_EXE = Path("webkit-2388", "Playwright.exe")


class CheckFailed(Exception):
    pass


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, label):
    if not ok:
        raise CheckFailed(label)


def browser_steps(url, engine):
    return [
        {"tool": "browse_page", "arguments": {
            "url": url, "engine": engine, "output": "text", "timeout": 180000}},
        {"tool": "browser_action", "arguments": {"action": "click", "selector": "#go"}},
        {"tool": "browser_action", "arguments": {
            "action": "evaluate", "value": "document.querySelector('#out').textContent"}},
    ]


def clicked_go(text):
    return text.partition("\n")[0].rstrip() == "Clicked: #go"


def wait_task_api(api_status, port, task_id, evidence, *, timeout=480):
    """Read one admitted task through its serving process, not a foreign store."""
    check(isinstance(task_id, str) and TASK_ID.fullmatch(task_id), "invalid minted task ID")
    base = f"http://127.0.0.1:{port}"
    path = f"/api/tasks/{task_id}"
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        response = api_status(base, "GET", path, timeout=min(5, remaining))
        status = evidence["http_status"] = response["status"]
        if status == 200:
            body = response["body"]
            check(body.get("task_id") == task_id, "task detail did not identify the admitted task")
            state = body.get("status")
            check(isinstance(state, str) and state in TASK_STATES | TERMINAL_STATES,
                  "task detail did not report a recognized status")
            evidence["status"] = state
            if state in TERMINAL_STATES:
                return state
        else:
            check(status in {0, 404, 503}, "task detail HTTP request was refused")
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    raise CheckFailed("task detail did not reach a terminal status before the deadline")


def settled_browser_sequence(rows, task_id, steps, retries):
    names = {step["tool"] for step in steps}
    browser = [row for row in rows if row.get("type") == "tool_call"
               and row.get("task_id") == task_id and row.get("tool") in names]
    ids = [row.get("tool_call_id") for row in browser]
    check(all(isinstance(cid, str) and cid.strip() for cid in ids) and len(set(ids)) == len(ids),
          "missing or repeated browser tool call ID")
    expected = [steps[0]] * retries + steps
    check(len(browser) == len(expected)
          and all(row.get("tool") == step["tool"] and row.get("args") == step["arguments"]
                  for row, step in zip(browser, expected)), "settled browser arguments or order did not match")
    # The browser produces a precise prefix; the legacy adapter records several
    # different refusals under LEGACY_UNAVAILABLE, so that code alone is insufficient.
    check(all(row.get("is_error") is True and row.get("tool_result_code") == "LEGACY_UNAVAILABLE"
              and str(row.get("result_preview") or "").startswith(PREPARING_NOTE) for row in browser[:retries]),
          "a navigation retry did not follow a BROWSER_PREPARING settlement")
    check(all(row.get("is_error") is False and row.get("status") == "ok" for row in browser[retries:]),
          "navigation, click or evaluation did not settle successfully")
    navigation, click, evaluation = (row.get("result_preview") or "" for row in browser[-3:])
    check("Browser smoke page" in navigation and "waiting" in navigation and clicked_go(click)
          and evaluation.partition("\n")[0].rstrip() == "clicked:1",
          "settled tool responses did not prove opening the page and one click")
    return [row["tool"] for row in browser]


def webkit_cache(exe, *, localappdata, data, cli):
    # browser._webkit_location accepts the Windows default, the managed data
    # cache and the active SDK's .local-browsers (here in the Windows user site).
    roots = (("fresh_windows_default", localappdata / "ms-playwright"),
             ("isolated_profile_cache", data / "playwright-browsers"),
             ("active_sdk_cache", cli.parent / ".local-browsers"))
    for label, root in roots:
        if exe == root.resolve() / WEBKIT_EXE and exe.is_file():
            return label
    return None


def main() -> bool:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "app-exe", "run-dir", "fixture-dir"):
        p.add_argument("--" + name, type=lambda text: Path(text).resolve(), required=True)
    p.add_argument("--fixture-head", required=True)
    p.add_argument("--chromium", required=True)
    a = p.parse_args()
    # Refuse accidental use outside the prepared working area or on the actual checkout.
    check(sys.platform == "win32" and os.environ.get("PROCESSOR_ARCHITECTURE") == "AMD64",
          "Windows x64 process required")
    check(not a.run_dir.exists() and not a.run_dir.is_relative_to(a.repo)
          and not a.repo.is_relative_to(a.run_dir), "fresh sibling run directory required")
    data = a.run_dir / "profile" / "data"
    data.mkdir(parents=True)
    localappdata = a.run_dir / "profile" / "localappdata"
    localappdata.mkdir()
    result = {"ok": False, "phase": "preflight", "scope": "published_launcher_source_handoff",
              "internal_driver_pipe": "not_observed", "update_button": "not_tested", "tray_quit": "not_tested",
              "engines": {engine: {"stage": "not_run"} for engine in ("chromium", "webkit")}}
    app = launcher = None
    live = {}
    snapshot = None
    try:
        sys.path[:0] = [str(a.repo), str(a.fixture_dir)]
        import psutil
        from browser_click_smoke import serve_smoke_page
        from devtools.benchmarks.common.server_runner import _api, _api_status
        from tests.system_e2e.harness import (
            ArtifactOracle, ScriptedStubModel,
            assert_settings_keyless, keyless_settings, message_text, turn_texts,
            wait_until, write_settings_file,
        )

        def git(*args):
            return subprocess.check_output(["git", "-C", str(a.repo), *args], text=True, timeout=15).strip()

        head = git("rev-parse", "HEAD")
        check(head == PRODUCT_COMMIT and (a.repo / ".git").is_dir() and git("rev-parse", "HEAD^{tree}") == PRODUCT_TREE
              and git("branch", "--show-current") == "ouroboros" and not git("status", "--porcelain"),
              "clean, named exact candidate required")
        fixture = a.fixture_dir.parent
        def fixture_git(*args):
            return subprocess.check_output(["git", "-C", str(fixture), *args], text=True, timeout=15).strip()

        check(not fixture.is_relative_to(a.repo) and not a.repo.is_relative_to(fixture)
              and fixture_git("rev-parse", "HEAD") == a.fixture_head
              and fixture_git("rev-parse", "HEAD^") == head
              and set(fixture_git("diff", "--name-status", "HEAD^", "HEAD").splitlines())
              == {"A\t" + path for path in QUAL_FILES}, "qualification must add only the three named files")
        check(git("rev-parse", SEED_SHA + "^{commit}") == SEED_SHA, "release commit object required")
        check(git("diff", "--name-only", SEED_SHA, head, "--", "ouroboros", "supervisor", "launcher.py"),
              "this probe expects the natural source handoff")
        seed = (a.app_exe.parent / "_internal").resolve()
        manifest = seed / "repo_bundle_manifest.json"
        bundle = seed / "repo.bundle"
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        snapshot = tuple(sha(x) for x in (a.app_exe, manifest, bundle))
        check(meta.get("app_version") == "7.13.2"
              and meta.get("release_tag") == "v7.13.2"
              and meta.get("source_sha") == SEED_SHA and meta.get("bundle_sha256") == snapshot[2], "official seed mismatch")
        result.update(candidate_head=head, candidate_tree=PRODUCT_TREE, fixture_head=a.fixture_head,
                      seed_commit=SEED_SHA, seed_hashes=list(snapshot))
        seed_driver = seed / "python-standalone" / "Lib" / "site-packages" / "playwright" / "driver" / "package"
        old_webkit = seed_driver / ".local-browsers" / "webkit-2336"
        check((seed_driver / "package.json").is_file()
              and json.loads((seed_driver / "package.json").read_text(encoding="utf-8"))["version"] == "1.62.0"
              and old_webkit.is_dir(), "published seed does not carry its previous SDK/WebKit")
        for cache in (localappdata / "ms-playwright", data / "playwright-browsers", seed_driver / ".local-browsers"):
            check(not (cache / WEBKIT_EXE.parts[0]).exists(), "new WebKit unexpectedly existed before first use")
        result["stale_seed"] = {"driver": "1.62.0", "webkit": "webkit-2336"}

        # Same setup/serving APIs as the repository's keyless tests, without their start_server.
        class TaskStub(ScriptedStubModel):
            """Never click after a failed navigation.

            A first-time browser installation answers BROWSER_PREPARING while its
            download continues in the server. Retry only that same navigation with a
            bounded delay. The single click is never repeated, including when its
            outcome is unknown.
            """

            def arm(self, marker, evidence):
                self.marker = marker
                self.evidence = evidence
                self.retries = 0
                self.tool_notes = []

            def _next_step(self, body):
                if not getattr(self, "marker", None) or not any(self.marker in text for text in turn_texts(body)):
                    return None
                self.tool_notes = [message_text(m) for m in body.get("messages", [])
                                   if isinstance(m, dict) and m.get("role") == "tool"]
                last = self.tool_notes[-1] if self.tool_notes else ""
                if self._script_index == 1:
                    if last.startswith(PREPARING_NOTE) and self.retries < 150:
                        self.retries += 1
                        time.sleep(2)
                        return self.script[0]
                    if not ("Browser smoke page" in last and "waiting" in last):
                        return None
                    self.evidence["browser_stage"] = "click"
                if self._script_index == 2:
                    if not clicked_go(last):
                        return None
                    self.evidence["browser_stage"] = "evaluate"
                return super()._next_step(body)

        with serve_smoke_page() as page, TaskStub() as stub:
            url = f"http://127.0.0.1:{page.server_port}/"
            settings = keyless_settings(stub, OUROBOROS_MAX_WORKERS=1)
            assert_settings_keyless(settings)
            write_settings_file(data / "settings.json", settings)
            allowed = {"PATH", "PATHEXT", "WINDIR", "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "TEMP", "TMP",
                       "USERPROFILE", "USERNAME", "HOMEDRIVE", "HOMEPATH", "APPDATA",
                       "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "PROGRAMDATA", "ALLUSERSPROFILE",
                       "OS", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"}
            env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
            env.update(LOCALAPPDATA=str(localappdata), OUROBOROS_APP_ROOT=str(data.parent),
                       OUROBOROS_DATA_DIR=str(data), OUROBOROS_REPO_DIR=str(a.repo),
                       OUROBOROS_SERVER_PORT="0", DEBUG="pw:browser", DEBUG_COLORS="0")
            result["phase"] = "boot"
            app = subprocess.Popen([str(a.app_exe), "--no-ui"], cwd=a.run_dir, env=env,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            result["published_launcher_pid"] = app.pid
            oracle = ArtifactOracle(data)

            def ready():
                port = oracle.server_port()
                if not port:
                    return None
                try:
                    # The launcher first records requested_port=0 and publishes the assigned port later.
                    record = json.loads((data / "state/server_process.json").read_text(encoding="utf-8"))
                    if record.get("port") != port or not record.get("pid"):
                        return None
                    health = _api(f"http://127.0.0.1:{port}", "GET", "/api/health", timeout=2)
                    return (port, record) if health.get("boot", {}).get("tasks_ready") is True else None
                except (OSError, json.JSONDecodeError):
                    return None

            bound = wait_until(ready, 420)
            check(bound, "matching launcher port and tasks_ready not observed")
            port, server = bound
            check(page.server_port != port, "the smoke page must not be the control API")
            proc = psutil.Process(server["pid"])
            parent = proc.parent()
            parent_argv = parent.cmdline() if parent else []
            check(app.poll() == 0 and parent is not None and server["port"] == port
                  and Path(server["server_path"]).resolve() == a.repo / "server.py"
                  and Path(proc.exe()).resolve() == seed / "python-standalone" / "python.exe"
                  and any(Path(arg).resolve() == a.repo / "launcher.py" for arg in parent_argv[1:] if not arg.startswith("-"))
                  and "--seed-bundle" in parent_argv
                  and Path(parent_argv[parent_argv.index("--seed-bundle") + 1]).resolve() == seed
                  and git("rev-parse", "HEAD") == head, "live source-launcher/candidate chain not proved")
            launcher = parent  # only after the process, command and seed have been bound to this run
            live.update(launcher=launcher, server=proc)
            lines = (data / "logs/launcher.log").read_text(encoding="utf-8", errors="replace")
            check("Loading managed source launcher through" in lines
                  and f"Agent pid {proc.pid} assigned to Windows Job Object" in lines,
                  "launcher handoff or managed server Job not observed")
            result["source_launcher_pid"], result["server_pid"] = launcher.pid, proc.pid
            log = data / "logs/agent_stdout.log"
            for engine in ("chromium", "webkit"):
                result["phase"] = engine
                offset = log.stat().st_size if log.exists() else 0
                observed = result["engines"][engine]

                def observe(which, offset=offset):
                    version = a.chromium if engine == "chromium" else ""
                    if engine != which:
                        raise RuntimeError("browser observation escaped its scenario")
                    notes = stub.tool_notes
                    conditions = f"Browser conditions: {engine} {version}" + (" (" if version else "")
                    check(len(notes) >= 3 and "Browser smoke page" in notes[-3] and "waiting" in notes[-3]
                          and conditions in notes[-1]
                          and clicked_go(notes[-2])
                          and notes[-1].partition("\n")[0].rstrip() == "clicked:1",
                          "the actual tool responses did not prove one click")
                    check(not version or "Chromium sandbox requested at launch" in notes[-1],
                          "sandbox request absent")
                    observed["browser_stage"] = "live_processes"
                    def debug_pids():
                        if not log.exists():
                            return set()
                        with log.open("rb") as fh:
                            fh.seek(offset)
                            return {int(pid) for pid in DEBUG_PID.findall(fh.read().decode("utf-8", "replace"))}

                    launched = wait_until(debug_pids, 8, interval=0.2) or set()
                    check(launched, "no Playwright browser launch diagnostics")
                    for node in proc.children(recursive=True):
                        try:
                            cli = next((Path(x).resolve() for x in node.cmdline()[1:]
                                        if Path(x).name.casefold() == "cli.js"), None)
                            if cli is None or not cli.is_relative_to(data / "state/python-userbase"):
                                continue
                            for browser in node.children(recursive=True):
                                exe = Path(browser.exe()).resolve()
                                if browser.pid not in launched:
                                    continue
                                if engine == "webkit":
                                    cache = webkit_cache(exe, localappdata=localappdata, data=data, cli=cli)
                                    if not cache:
                                        continue
                                if version and (exe.name.lower() != "chrome-headless-shell.exe"
                                                or exe.parent.name != f"ouroboros-cft-{version}-win64" or any(
                                        arg.split("=", 1)[0] == "--no-sandbox" for arg in browser.cmdline()[1:])):
                                    continue
                                sdk = next((d.version for d in importlib.metadata.distributions(path=[str(cli.parents[3])])
                                            if str(d.metadata.get("Name", "")).lower() == "playwright"), None)
                                js = json.loads(cli.with_name("package.json").read_text(encoding="utf-8"))["version"]
                                check((sdk, js) == ("1.65.3", "1.65.2"), "wrong live SDK/driver")
                                live[engine + "_driver"], live[engine + "_browser"] = node, browser
                                observed.update(clicked=1, sdk=sdk, driver=js, browser_pid=browser.pid,
                                                driver_pid=node.pid, executable=exe.name,
                                                revision=WEBKIT_EXE.parts[0] if not version else version,
                                                debug_log="profile/data/logs/agent_stdout.log",
                                                debug_pid_match=True,
                                                chromium_sandbox_requested=True if version else None,
                                                navigation_retries=stub.retries)
                                if engine == "webkit":
                                    observed["webkit_cache"] = cache
                                observed["browser_stage"] = "observed"
                                return observed
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    raise RuntimeError("live browser/driver did not match the launcher debug stream")

                def before_final(_body, engine=engine):
                    try:
                        observe(engine)
                    except Exception as exc:
                        observed["error"] = str(exc) if isinstance(exc, CheckFailed) else type(exc).__name__
                    return {"final": "QUAL-WIN-LAUNCH complete"}

                observed.update(stage="submit", browser_stage="navigation")
                stub.arm(f"QUAL-WIN-LAUNCH ordinary {engine}", observed)
                stub._script_index = 0
                steps = browser_steps(url, engine)
                stub.script[:] = [*steps, before_final]
                ack = _api(f"http://127.0.0.1:{port}", "POST", "/api/tasks", {"description": stub.marker})
                task_id = ack.get("task_id")
                check(ack.get("ok") is True and isinstance(task_id, str) and TASK_ID.fullmatch(task_id),
                      "ordinary task was not admitted")
                detail = {}
                observed.update(task_id=task_id, stage="task_detail", task_detail=detail)
                terminal = wait_task_api(_api_status, port, task_id, detail)
                check(terminal == "completed", "ordinary task did not complete")
                observed["stage"] = "browser_evidence"
                check(stub.script_consumed() and observed.get("debug_pid_match"),
                      "script or live browser evidence not observed")
                # These ordinary tasks use the disposable profile's shared drive.
                observed["tool_sequence"] = settled_browser_sequence(
                    oracle.tools_rows(), task_id, steps, stub.retries)
                observed["stage"] = "process_exit"
                _, remaining = psutil.wait_procs([live[engine + "_driver"], live[engine + "_browser"]], timeout=20)
                observed["exited_after_task"] = not remaining
                check(not remaining, "task completed but its browser or driver did not exit")
                observed["stage"] = "observed"
            check(git("rev-parse", "HEAD") == head and git("rev-parse", "HEAD^{tree}") == PRODUCT_TREE,
                  "checkout moved during boot/tools")
            result["ok"], result["phase"] = True, "observed"
    except Exception as error:
        # Never emit HTTP/stub envelopes, environment, configuration, filenames or traceback in the public summary.
        import traceback
        (a.run_dir / "profile" / "controller-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        result["error_type"] = type(error).__name__
        if isinstance(error, CheckFailed):
            result["check"] = str(error)
    finally:
        # This is a disposable runner, not a Quit test. Signal only the captured launcher identity.
        result["cleanup"] = "targeted_process_termination_not_tray_quit"
        for measured in list(live.values()):
            try:
                measured.terminate()  # psutil checks PID + creation identity before sending
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if app is not None and app.poll() is None:
            try:
                app.terminate()  # original Popen handle, never search by process name
                app.wait(10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if app is not None:
            result["published_launcher_exit_code"] = app.poll()
        if live:
            gone, held = psutil.wait_procs(list(live.values()), timeout=20)
            for measured in held:
                try:
                    measured.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if held:
                later, held = psutil.wait_procs(held, timeout=10)
                gone.extend(later)
            result["exit"] = {role: {"pid": measured.pid, "confirmed": measured in gone} for role, measured in live.items()}
            result["ok"] &= not held
        if snapshot is not None:
            result["seed_unchanged"] = snapshot == tuple(sha(x) for x in (a.app_exe, manifest, bundle))
            result["ok"] &= result["seed_unchanged"]
        public = a.run_dir / "public"
        public.mkdir()
        (public / "launcher-qualification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result["ok"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
