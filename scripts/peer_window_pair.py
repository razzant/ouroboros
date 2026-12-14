"""Owner choice №9 (#4920) in a real desktop window, shared by the three native drivers.

Two real installations of this checkout run side by side, each ``server.py`` with its own home, data and port under
one fresh work root: Home, the window's own core, opened as ``launcher.py`` opens it
(``http://127.0.0.1:<port>/?_ouro_desktop=1``), and Velm, which the window reaches only through a loopback door that
names every visitor as one LAN client (TEST-NET-2), so Velm's core asks for its own password. While both are stopped
they are linked as owners link them (``peer_links``: invitation, introduction, both codes confirmed; only the
introduction's network hop is a direct call) and seeded: Main rows on both, one project with rows and one file on Velm.

The journey drives the real interface and ``PeerVisitApi`` while recording Panic and the external browser handoff
without running either. It checks visible sign-in with its reply and its arrival held across native Home, Files →
Download → native choice, separate drafts, warm re-entry to Main from an open Project, reader or New project
prompt, both Home controls and notification return. A wrong installation must be hidden; an unreachable address is named.
Replacing the guest exercises cold recovery in the same process, including with macOS's in-memory store.

An empty ``--evidence-dir`` outside the checkout receives ``<witness>.json`` (checks, phased timings, requests and
engine facts) and the nine window-only ``FRAMES`` (also ``failure.png`` on error). Exit: 0 all observed; 1 failed or
incomplete checks; 2 refuse/timeout with evidence so far; 3 checks pass but frames are missing. Caught exceptions
report the stage, class and file:line places. Run only through
``scripts/safe_test.py`` on a disposable runner. Profiles and synthetic data stay in the loopback pair's work root.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import http.server
import json
import math
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable, Mapping

from scripts.peer_window_fixture import Door, failure_line, free_port, link
from scripts.peer_window_fixture import runner_refusal as runner_refusal

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHEMA = "ouroboros-peer-window/3"
PASSWORD = "pair-window-password"  # synthetic: Velm's network password for this run
PROJECT, PROJECT_NAME = "benchmark-sweep", "Benchmark sweep"
FILE_NAME, FILE_BYTES = "pair-note.txt", b"A synthetic file kept on Velm.\n"
# A valid 1x1 RGBA PNG: the shared tests/_vision_media_fixtures.py input. The reader phase needs
# the browser to decode it, and several same-sized constants in the tree carry a broken IDAT CRC.
PHOTO = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII=")
PHOTO_VIEW = "dialog.document-reader[open]"
FRAMES = ("01-home", "02-guest-signin", "03-guest-main", "04-guest-project", "05-home-returned", "06-wrong-address",
          "07-unreachable", "08-guest-file-reader", "09-guest-main-returned")
PANIC = "launcher_peer_strip"  # launcher_peer.PANIC_INGRESS
NOTIFICATION = "pair-window-notification"
MISMATCH = "A different Ouroboros answered. Return Home and check its address."
UNREACHABLE = "This Ouroboros did not open. Return Home and try again."
_PNG = b"\x89PNG\r\n\x1a\n"
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback only, whatever the runner's proxy


def arguments(argv: list[str] | None, doc: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(doc or "").strip().splitlines()[0])
    parser.add_argument("--evidence-dir", required=True, type=pathlib.Path,
                        help="an empty folder outside this checkout for the report and the frames")
    parser.add_argument("--timeout", type=float, default=840.0, help="seconds before the run is cut off")
    parser.add_argument("--disposable-runner", action="store_true",
                        help="this machine is thrown away after the run (CI=true says so on a hosted runner)")
    args = parser.parse_args(argv)
    out = args.evidence_dir.resolve()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("the timeout is a positive number of seconds")
    if out == ROOT or ROOT in out.parents or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        parser.error("choose an empty evidence folder outside this checkout")
    args.evidence_dir = out
    return args


class Evidence:
    """``<witness>.json`` as it stands: written whole each time, so a cut-off run leaves what was seen until then."""

    witness = ""

    def __init__(self, out: pathlib.Path) -> None:
        self.out, self.checks, self.phases, self.facts, self.frames = out, [], [], {}, {}
        self.screenshot: dict = {"ok": False, "error": "not taken"}
        self.step = "start"
        self.final: int | None = None
        self.result: tuple[bool, str] | None = None  # the journey's (finished, error), written again after the stop
        self._lock = threading.Lock()

    def check(self, name: str, ok: bool, detail: Any = "", *, phase: str = "") -> None:
        phase = phase or self.step
        with self._lock:
            self.checks.append({"phase": phase, "name": name, "ok": ok, "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'} [{phase}] {name}: "
              f"{json.dumps(detail, default=str)[:400]}", flush=True)

    def frame(self, name: str, error: str = "") -> None:
        """Note ``NAME.png``, written by the driver (or why not); a broken file is removed, never published."""
        path = self.out / f"{name}.png"
        data = b"" if error or not path.is_file() else path.read_bytes()
        good = data.startswith(_PNG) and len(data) >= 2000
        if not good:
            with contextlib.suppress(OSError):
                path.unlink()
        with self._lock:
            self.frames[name] = {"bytes": len(data)} if good else {"error": error or f"an image of {len(data)} bytes"}
            missing = [frame for frame in FRAMES if "bytes" not in self.frames.get(frame, {})]
            self.screenshot = {"ok": not missing, "frames": dict(self.frames), "missing": missing}

    def write(self, *, finished: bool, error: str = "") -> int:
        with self._lock:
            checks_ok = finished and not error and bool(self.checks) and all(row["ok"] is True for row in self.checks)
            ok = checks_ok and self.screenshot.get("ok") is True
            document = {"schema": SCHEMA, "witness": self.witness, "ok": ok, "checks_ok": checks_ok,
                        "finished": finished, "error": error, "step": self.step, "phases": list(self.phases),
                        "screenshot": self.screenshot, "facts": dict(self.facts), "checks": list(self.checks)}
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / f"{self.witness or 'peer-window'}.json").write_text(
                json.dumps(document, indent=2, default=str), encoding="utf-8")
            return 0 if ok else 3 if checks_ok else 1


# -- the pair ----------------------------------------------------------------------------------------------------
class ModelStub:
    """Both cores' OpenAI-compatible provider on loopback: one model listed, every call answered "OK"."""

    def __init__(self) -> None:
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def _send(self, text: str, kind: str = "application/json", status: int = 200) -> None:
                body = text.encode("utf-8")
                with contextlib.suppress(OSError):
                    self.send_response(status)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/props":  # names its program as llama.cpp does: an unnamed server needs consent
                    self._send(json.dumps({"default_generation_settings": {"n_ctx": 2_000_000}, "total_slots": 1}))
                elif self.path.rstrip("/") == "/v1/models":
                    self._send(json.dumps({"object": "list", "data": [{"id": "mock-model", "object": "model"}]}))
                else:
                    self._send("{}", status=404)

            def do_POST(self) -> None:
                size = int(self.headers.get("Content-Length") or 0)
                stream = (json.loads(self.rfile.read(size) or b"{}") or {}).get("stream") is True
                answer = {"id": "pair-window", "object": "chat.completion", "model": "mock-model",
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       ("delta" if stream else "message"): {"role": "assistant", "content": "OK"}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
                if stream:
                    self._send(f"data: {json.dumps(answer)}\n\ndata: [DONE]\n\n", "text/event-stream")
                else:
                    self._send(json.dumps(answer))

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, name="peer-window-model", daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Core:
    """One installation: this checkout's real ``server.py`` with its own home, data and port, in its own container."""

    def __init__(self, root: pathlib.Path, model_url: str, *, password: str = "") -> None:
        from ouroboros.test_environment import isolated_environment, owned_process_temp

        self.root = root
        self.env = isolated_environment(root, ROOT, process_temp=owned_process_temp())
        self.data = pathlib.Path(self.env["OUROBOROS_DATA_DIR"])
        self.files = root / "files"
        self.files.mkdir(parents=True, exist_ok=True)
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        model = "openai-compatible::mock-model"
        (self.data / "settings.json").write_text(json.dumps({
            "OUROBOROS_MODEL": model, "OUROBOROS_MODEL_LIGHT": model, "OUROBOROS_MODEL_FALLBACKS": model,
            "OPENAI_COMPATIBLE_API_KEY": "pair-window-key", "OPENAI_COMPATIBLE_BASE_URL": model_url,
            "OUROBOROS_MAX_WORKERS": 1, "OUROBOROS_RUNTIME_MODE": "light",
            "OUROBOROS_STARTER_SKILLS": "[]"}), encoding="utf-8")  # a ready provider would clone the skill hub
        self.env.update({"OUROBOROS_SERVER_HOST": "127.0.0.1", "OUROBOROS_SERVER_PORT": str(self.port),
                         "OUROBOROS_HOST_SERVICE_PORT": str(free_port()), "OUROBOROS_NETWORK_PASSWORD": password,
                         "OUROBOROS_MAX_WORKERS": "1", "OUROBOROS_UI_DIR": "",  # "": the built-in interface
                         "OUROBOROS_DISABLE_MANAGED_UPDATES": "1",  # no managed remote here
                         "OUROBOROS_FILE_BROWSER_DEFAULT": str(self.files)})  # a LAN visitor's Files root
        self.env.pop("FORWARDED_ALLOW_IPS", None)  # the core's own default: trust its 127.0.0.1 door
        self.log = root / "core.log"
        self.boots = 0
        self._proc = self._container = self._stream = None

    def start(self) -> None:
        from ouroboros.process_containment import ProcessContainer

        self.boots += 1
        self._stream = self.log.open("ab")
        self._container = ProcessContainer(lifeline=True, overload=True)  # the tree dies with this process
        self._proc = self._container.spawn([sys.executable, "server.py"], cwd=str(ROOT), env=self.env,
                                           stdout=self._stream, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 180
        self._until(deadline, "/api/health", lambda body: True)
        self._until(deadline, "/api/state", lambda body: json.loads(body).get("supervisor_ready") is True)

    def _until(self, deadline: float, path: str, ready: Callable[[bytes], bool]) -> None:
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                break
            try:
                with _LOCAL.open(self.url + path, timeout=3) as response:
                    if response.status == 200 and ready(response.read()):
                        return
            except Exception:  # not yet up: keep asking until the deadline
                pass
            time.sleep(0.4)
        raise TimeoutError

    def stop(self) -> None:
        proc, container, stream = self._proc, self._container, self._stream
        self._proc = self._container = self._stream = None
        if container is None:
            return
        error = ""
        try:
            if proc.poll() is None:
                proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=30)  # the reap below takes what is left and names it
        finally:
            try:
                error = container.reap()
            finally:
                container.close()
                stream.close()
        if error:
            raise RuntimeError(f"{self.root.name}: its processes did not all stop: {error}")


class Pair:
    """Home and Velm: two installations of this checkout, linked and seeded while stopped, then running; Velm's door,
    an address showing Home's pages instead (``wrong``) and one nothing answers (``unreachable``)."""

    def __init__(self, work: pathlib.Path) -> None:
        self.model = ModelStub()
        self.home = Core(work / "home", self.model.url)
        self.velm = Core(work / "velm", self.model.url, password=PASSWORD)
        # This process is the window's launcher: its visits read Home's data (``ouroboros.config.DATA_DIR``).
        os.environ.update({key: self.home.env[key] for key in ("OUROBOROS_APP_ROOT", "OUROBOROS_DATA_DIR",
                                                               "OUROBOROS_REPO_DIR", "OUROBOROS_SETTINGS_PATH")})
        from ouroboros import config

        if pathlib.Path(config.DATA_DIR).resolve() != self.home.data.resolve():
            raise RuntimeError("ouroboros.config was imported before Home's data root was chosen")
        self.door = self.wrong = None
        self._closed = socket.socket()  # bound, never listening: an address nothing answers, no racing free port
        self._closed.bind(("127.0.0.1", 0))
        self.unreachable = f"http://127.0.0.1:{self._closed.getsockname()[1]}"
        self.link_url = f"{self.unreachable}/peer-witness-link"  # no listener and no external DNS, even on a regression
        self.link_id = self.home_place = self.velm_id = ""
        self.project_chat_id = ""

    def start(self) -> None:
        from ouroboros.install_identity import recorded_id

        for core in (self.home, self.velm):  # the first boot: each installation makes its identity and stores
            core.start()
        for core in (self.home, self.velm):
            core.stop()
        home_id, velm_id = recorded_id(self.home.data), recorded_id(self.velm.data)
        if not home_id or not velm_id or home_id == velm_id:
            raise RuntimeError("the first boots did not establish two distinct install identities")
        self._link()
        if self.velm_id != velm_id:
            raise RuntimeError("Home's link must point to Velm's booted identity")
        self._seed()
        for core in (self.home, self.velm):
            core.start()
        self.door, self.wrong = Door(self.velm.port), Door(self.home.port)

    def _link(self) -> None:
        """Velm invites (calling Home "Atlas"), Home accepts (calling it "Velm"), both confirm the code."""
        from ouroboros import peer_link_store
        from ouroboros.install_identity import acting_as

        inviter, accepter = self.velm.data, self.home.data
        view, _ = link(inviter, accepter, inviter_url=self.velm.url, accepter_url=self.home.url,
                       inviter_calls="Atlas", accepter_calls="Velm")
        self.link_id, self.home_place = view["link_id"], view["place_id"]
        with acting_as(accepter):
            self.velm_id = peer_link_store.read_registry(accepter)["links"][self.link_id]["peer_install_id"]

    def _seed(self) -> None:
        from ouroboros import dialogue_store
        from ouroboros.artifacts import store_task_artifact_bytes
        from ouroboros.install_identity import acting_as, canonical_root
        from ouroboros.projects_registry import create_project
        from ouroboros.task_results import write_task_result

        def rows(prefix: str, count: int, chat_id: int, hour: int) -> list[dict]:
            return [{"ts": f"2026-12-13T{hour:02d}:{index:02d}:00Z", "chat_id": chat_id,
                     "direction": "out" if index % 2 else "in", "text": f"{prefix} {index:02d}"}
                    for index in range(count)]

        home, velm = self.home.data, self.velm.data
        # Unlike pytest, this standalone witness has no autouse fixture granting the temporary store's identity.
        for root, name in ((home, "Atlas"), (velm, "Velm")):
            with acting_as(root):
                for row in rows(f"{name} main seed", 6, 1, 9):
                    dialogue_store.append(root, "chat", row)
        with acting_as(velm):
            dialogue_store.append(velm, "chat", {"ts": "2026-12-13T09:06:00Z", "chat_id": 1, "direction": "in",
                                                 "text": self.link_url})
            task, name = "pair-reader", f"chat-media-{hashlib.sha256(PHOTO).hexdigest()}.png"
            store_task_artifact_bytes(velm, task, name, PHOTO)
            write_task_result(velm, task, "completed", chat_id=1, result="Synthetic reader fixture")
            dialogue_store.append(velm, "chat", {"ts": "2026-12-13T09:07:00Z", "chat_id": 1, "direction": "out",
                                                 "type": "photo", "task_id": task, "mime": "image/png",
                                                 "text": "Velm's sample photo", "caption": "Velm's sample photo",
                                                 "download_url": f"/api/tasks/{task}/artifacts/{name}"})
            chat_id = create_project(velm, PROJECT, name=PROJECT_NAME)["chat_id"]
            self.project_chat_id = str(chat_id)
            for row in rows("Sweep row", 5, chat_id, 8):
                dialogue_store.append(velm, "chat", row)
            (self.velm.files / FILE_NAME).write_bytes(FILE_BYTES)
        if canonical_root() != home:
            raise RuntimeError("the native launcher must be acting as Home again after seeding")

    def facts(self) -> dict:
        return {"boots": {"home": self.home.boots, "velm": self.velm.boots},
                "doors": {"velm": list(self.door.records) if self.door else [],
                          "wrong": list(self.wrong.records) if self.wrong else []}}

    def close(self) -> list[str]:
        problems = []
        stops = [door.close for door in (self.door, self.wrong) if door is not None]
        for stop in (*stops, self.velm.stop, self.home.stop, self.model.close, self._closed.close):
            try:
                stop()
            except Exception as exc:  # keep stopping the rest; the evidence names it
                problems.append(failure_line("stop", exc))
        return problems


class Background:
    """Host actions this window can record without starting a browser or panicking the runner."""

    def __init__(self, port: int) -> None:
        self.window: Any = None
        self.panic, self.shutdown = threading.Event(), threading.Event()
        self.port, self.panics, self.opened = port, [], 0
        self.browsed: list[str] = []
        self.zoom = types.SimpleNamespace(info=lambda: {"supported": True, "percent": 100})

    def read_port(self) -> int:
        return self.port

    def request_panic(self, ingress: str) -> None:
        self.panics.append(ingress)

    def open_external(self, url: str) -> None:
        self.browsed.append(url)

    def show_window(self) -> None:
        self.opened += 1


def bridge(background: Background) -> Any:
    """The page's ``pywebview.api``: ``DesktopApi``'s own visit door (``PeerVisitApi``) over the stand-in."""
    from ouroboros.launcher_peer import PeerVisitApi

    class Api(PeerVisitApi):
        def __init__(self) -> None:
            self._background = background

    return Api()


# -- the journey ---------------------------------------------------------------------------------------------------
def _js(value: Any) -> str:
    return json.dumps(value)


CONNECTED = ("return !!(window.__ouroWs && window.__ouroWs.isConnected && window.__ouroWs.isConnected()) "
             "&& !!document.querySelector('#chat-input')")
ON_MAIN = ("const m = document.querySelector('#page-chat.active #chat-messages'); "
           "return !!m && m.textContent.includes(%s)")
STORED = ("return [localStorage, sessionStorage].some((s) => { for (let i = 0; i < s.length; i++) "
          "if (String(s.getItem(s.key(i))).includes(%s)) return true; return false; })")
REFUSED = ("const form = document.querySelector('form.gate'); const unlock = form?.querySelector('button[type=submit]'); "
           "return {said: form?.querySelector('.gate-error[role=alert]')?.textContent.trim(), "
           "enabled: !!unlock && !unlock.disabled, interface: !!document.querySelector('#chat-input'), "
           "same_page: window.__pwForm === 'first'}")
WATCH_LOGIN = """
const fetchLogin = window.fetch;
window.fetch = function(input, options) {
    const request = fetchLogin.call(this, input, options);
    if (input !== '/auth/login' || options?.method !== 'POST') return request;
    window.fetch = fetchLogin;
    request.then((response) => {
        const json = response.json.bind(response);
        response.json = function() {
            const body = json();
            body.then(value => { window.__pwLogin = [response.status, value?.ok === true]; }, () => {});
            return body;
        };
    }, () => {});
    return request;
};
addEventListener('ouro-peer-visibility', event => { window.__pwLoginAway = event.detail.away; });
sessionStorage.setItem('pair-window-login-view', %s);
return true;
"""
FACE_PAINT = ("svg => svg?.localName === 'svg' && svg.querySelector('path') ? [...svg.children].map(e => "
              "[e.localName, e.getAttributeNames().sort().map(name => [name, e.getAttribute(name)])]) : null")
VALUE = "const f = document.querySelector(%s); return f && f.value"
CENTRE = ("JSON.stringify((() => { const e = document.querySelector(%s); if (!e) return null; "
          "e.scrollIntoView({block:'nearest',inline:'nearest'}); const r = e.getBoundingClientRect(); "
          "const x = r.left + r.width / 2, y = r.top + r.height / 2; "
          "return !e.disabled && r.width && r.height && e.contains(document.elementFromPoint(x, y)) ? [x,y] : null; })())")
WRONG = "pair-window-not-the-password"  # synthetic


class Journey:
    """The shared journey on pywebview's worker; the drivers own visibility, presses, a real save and geometry."""

    def __init__(self, driver: Any, pair: Pair, background: Background, evidence: Evidence) -> None:
        self.d, self.pair, self.background, self.evidence = driver, pair, background, evidence
        nonce = uuid.uuid4().hex[:8]
        self.drafts = {"home": f"HOME-MAIN-DRAFT-{nonce}", "main": f"VELM-MAIN-DRAFT-{nonce}",
                       "project": f"VELM-PROJECT-DRAFT-{nonce}"}
        self.visit_query = {"_ouro_visit": [pair.link_id], "_ouro_guest": ["1"]}
        self.face = f'.sidebar-head [data-peer-link="{pair.link_id}"]'
        self.project = f'[id="panel-pchat-{PROJECT}"]'
        self.project_input = f"{self.project} .chat-input-wrap textarea"
        self.project_open = (f"const p = document.querySelector({_js('#project-panel.open ' + self.project)}); "
                             "return !!p?.getClientRects().length && p.textContent.includes('Sweep row 04')")
        self.home_load = self.warm = ""
        self.chosen_face = None
        self._calls = 0

    # -- asking the window ---------------------------------------------------------------------------------------
    def js(self, guest: bool, body: str) -> Any:
        """BODY, a synchronous function body, in the guest or the primary page; what it returned."""
        text = self.d.js(guest, "JSON.stringify({v: (() => {" + body + "\n})()})")
        if not isinstance(text, str):
            raise RuntimeError(f"the {'guest' if guest else 'primary'} page gave no answer")
        return json.loads(text).get("v")

    def ask(self, guest: bool, body: str) -> Any:
        """``js`` for a wait while a document may be replaced under it: a failed question is None."""
        try:
            return self.js(guest, body)
        except Exception:
            return None

    def settle(self, read: Callable[[], Any], accept: Callable[[Any], bool] = bool, timeout: float = 30.0) -> Any:
        """READ until ACCEPT takes it or the time is up; the last value either way."""
        deadline = time.monotonic() + timeout
        while True:
            value = read()
            if accept(value) or time.monotonic() > deadline:
                return value
            time.sleep(0.15)

    def wait(self, what: str, read: Callable[[], Any], accept: Callable[[Any], bool] = bool,
             timeout: float = 30.0) -> Any:
        value = self.settle(read, accept, timeout)
        if not accept(value):
            raise TimeoutError(f"{what}: last seen {str(value)[:300]}")
        return value

    def until(self, what: str, guest: bool, body: str, timeout: float = 30.0) -> Any:
        return self.wait(what, lambda: self.ask(guest, body), bool, timeout)

    def shown(self, on: bool = True, timeout: float = 30.0) -> dict:
        return self.wait("the visit strip shown" if on else "back home", self.d.surface,
                         lambda state: bool(state) and state["shown"] is on, timeout)

    def guest_visible(self, what: str) -> None:
        state = self.settle(self.d.surface, lambda s: s["guest_visible"] and not s["home_visible"], 10)
        self.require(what, state["shown"] and state["guest_visible"] and not state["home_visible"], state)

    def check(self, name: str, ok: Any, detail: Any = "") -> None:
        self.evidence.check(name, bool(ok), detail)

    def require(self, name: str, ok: Any, detail: Any = "") -> None:
        """A check the rest of the journey stands on: when it fails, the run stops here, named."""
        self.check(name, ok, detail)
        if not ok:
            raise AssertionError(name)

    def frame(self, name: str) -> None:
        try:
            self.d.shot(self.evidence.out / f"{name}.png")
            self.evidence.frame(name)
        except Exception as exc:  # an image is evidence of the window, never the behaviour: the journey goes on
            self.evidence.frame(name, failure_line(self.evidence.step, exc))

    def click(self, guest: bool, selector: str) -> None:
        """A page's own click, after this answer (a click that navigates may cancel the reply)."""
        find = f"const e = document.querySelector({_js(selector)}); "
        self.until(f"{selector} to click", guest, find + "return !!e?.getClientRects().length && !e.disabled")
        if not self.js(guest, find + "if (!e?.getClientRects().length || e.disabled) return false; "
                                   "setTimeout(() => e.click(), 0); return true"):
            raise RuntimeError(f"{selector} stopped accepting clicks")

    def press(self, selector: str, *, trusted: bool = False) -> None:
        self.until(f"the guest control {selector} is reachable", True, f"return {CENTRE % _js(selector)} !== 'null'")
        self.d.press(selector)
        if trusted:
            self.require("a native input gesture reached the guest", self.evidence.facts["guest_presses"][-1] != "page click")

    def fill(self, guest: bool, selector: str, text: str) -> None:
        """TEXT in a field as typing leaves it: its value, then the input event the page listens to."""
        self.until(f"{selector} to type in", guest, f"return !!document.querySelector({_js(selector)})")
        self.js(guest, f"const f = document.querySelector({_js(selector)}); f.focus(); f.value = {_js(text)}; "
                       "f.dispatchEvent(new Event('input', {bubbles: true})); return true")

    def type(self, guest: bool, selector: str, text: str) -> None:
        """A draft: filled, then kept by the page's own draft store."""
        self.fill(guest, selector, text)
        self.until(f"the draft kept by {'the guest' if guest else 'Home'}", guest, STORED % _js(text), 15)

    def sign_in(self, password: str) -> None:
        self.fill(True, "form.gate #password", password)
        self.press("form.gate button[type=submit]")

    def logins(self) -> list[int | None]:
        return [row["status"] for row in self.pair.door.records
                if row["method"] == "POST" and row["path"] == "/auth/login"]

    def open_main(self, guest: bool) -> None:
        self.click(guest, "#primary-sidebar .nav-ouro")
        self.until("Main", guest, "return !!document.querySelector('#page-chat.active')")

    def call(self, origin: str, *, confirmed: bool = False) -> Any:
        """The primary's visit API for negative-address probes without changing the saved face."""
        self._calls += 1
        key = f"call{self._calls}"
        confirmation = ", true" if confirmed else ""
        self.js(False, f"window.__pw.{key} = null; window.pywebview.api.open_peer_ui({_js(self.pair.link_id)}, "
                       f"{_js(self.pair.velm_id)}, {_js(origin)}{confirmation}).then((v) => {{ window.__pw.{key} = v; }}, "
                       f"(e) => {{ window.__pw.{key} = {{error: String(e)}}; }}); return true")
        return self.wait("the door's answer", lambda: self.ask(False, f"return window.__pw.{key}"),
                         lambda value: value is not None, 20)

    def log(self) -> list:
        return self.ask(False, "return window.__pw.log") or []

    def enter(self) -> None:
        self.click(False, self.face)
        self.shown()

    def home_again(self, how: str) -> None:
        state = self.shown(False)
        self.wait("Home's page told it is shown", self.log,
                  lambda log: [entry for entry in log if entry.startswith("away:")][-1:] == ["away:false"], 10)
        page = self.js(False, "return {load: window.__pw.load, draft: document.querySelector('#chat-input')?.value}")
        self.check(f"{how} shows the same Home page and draft", state["home_visible"] and not state["guest_visible"]
                   and page["load"] == self.home_load and page["draft"] == self.drafts["home"], page)

    # -- the phases ----------------------------------------------------------------------------------------------
    def run(self) -> None:
        finished, error = False, ""
        try:
            for phase in (self.home, self.address, self.draft, self.door, self.signin, self.links, self.download,
                          self.guest, self.again, self.reader_return, self.project_prompt, self.home_face,
                          self.notification, self.wrong_address, self.unreachable, self.stored):
                self.evidence.step, began, passed = phase.__name__, time.monotonic(), False
                try:
                    phase()
                    passed = True
                finally:
                    self.evidence.phases.append({"name": phase.__name__, "ok": passed,
                                                 "seconds": round(time.monotonic() - began, 1)})
            finished, self.evidence.step = True, "done"
        except Exception as exc:
            error = failure_line(self.evidence.step, exc)
            self.frame("failure")
        finally:
            self.evidence.facts.update(panics=list(self.background.panics), window_opened=self.background.opened,
                                       home_log=self.log())
            self.evidence.result = (finished, error)
            if self.evidence.final is None:  # what was seen, should the stop that follows be cut off
                self.evidence.write(finished=finished, error=error)
            with contextlib.suppress(Exception):
                self.d.window.destroy()

    def home(self) -> None:
        """Home's own page in the app window, its Main with its history, the desktop door in reach."""
        if not self.d.window.events.loaded.wait(90):
            raise TimeoutError("Home's page did not load in the window")
        self.until("Home connected", False, CONNECTED, 90)
        self.evidence.facts["engine"] = self.d.facts()
        seen = self.js(False, "window.__pw = {load: Math.random().toString(36).slice(2), log: []}; "
                              "addEventListener('ouro-peer-visibility', (e) => window.__pw.log.push("
                              "'away:' + Boolean(e.detail && e.detail.away))); "
                              "document.cookie = 'pw_home=1; path=/; max-age=900'; return {url: location.href, "
                              "door: typeof (window.pywebview && window.pywebview.api "
                              "&& window.pywebview.api.open_peer_ui)}")
        self.home_load = self.js(False, "return window.__pw.load")
        self.check("Home's own page opens in the app window with the desktop door", "_ouro_desktop=1" in seen["url"]
                   and seen["door"] == "function", seen)
        self.open_main(False)
        self.until("Home's Main with its history", False, ON_MAIN % _js("Atlas main seed 05"))
        refused = self.call(self.pair.home.url) or {}
        self.check("this installation's own address is refused at the door", refused.get("ok") is False
                   and refused.get("error") == "That address is this installation.", refused)

    def address(self) -> None:
        """Velm's address, typed on Home only (Circles) and saved on this device; Velm's face then opens it here."""
        row = f'[data-own-row="{self.pair.home_place}"]'
        self.click(False, '[data-nav-page="circles"]')
        self.until("Velm's row in Circles", False, f"return !!document.querySelector({_js(row)})")
        self.js(False, f"const r = document.querySelector({_js(row)}); "
                       "if (!r.open) r.querySelector(':scope > summary').click(); return true")
        self.fill(False, f'{row} input[data-peer-origin="{self.pair.link_id}"]', self.pair.door.url)  # kept on Save
        self.click(False, f'{row} [data-own-act="save-origin"][data-place="{self.pair.home_place}"]')
        seen = self.settle(lambda: self.ask(False, f"const f = document.querySelector({_js(self.face)}); "
                                                   "return {label: f && f.getAttribute('aria-label'), "
                                                   "kept: String(localStorage.getItem('ouroboros.peer-ui.v1'))"
                                                   f".includes({_js(self.pair.door.url)})}}"),
                           lambda value: bool(value) and value["label"] == "Open Velm here" and value["kept"])
        self.require("Velm's address is saved on this device and its face says it opens here", bool(seen)
                     and seen["label"] == "Open Velm here" and seen["kept"], seen)

    def draft(self) -> None:
        self.open_main(False)
        self.type(False, "#chat-input", self.drafts["home"])
        self.chosen_face = self.until(
            "Velm's visible face in Home's sidebar", False,
            f"const s = document.querySelector({_js(self.face + ' .peer-face svg')}); "
            f"return s?.getClientRects().length && ({FACE_PAINT})(s)",
        )
        self.frame("01-home")

    def door(self) -> None:
        """Velm's face: Velm's own sign-in in this window, a guest without Home's bridge, cookies or words."""
        before = len(self.pair.door.records)
        self.enter()
        self.wait("Velm's sign-in response", lambda: self.pair.door.records[before:] and self.pair.door.records[before],
                  lambda row: isinstance(row, dict) and row["status"] is not None, 90)
        self.guest_visible("the native guest is already visible at sign-in, not just its strip")
        self.until("Velm's rendered sign-in", True, "return !!document.querySelector('form.gate #password')?.getClientRects().length")
        first = self.pair.door.records[before]
        self.check("Velm's face opens Velm's own address first, which asks for its password",
                   first.get("method") == "GET" and first.get("path") == "/" and first.get("status") == 401
                   and urllib.parse.parse_qs(first.get("query", "")) == self.visit_query, first)
        seen = self.js(True, "return {bridge: typeof window.pywebview, handler: Boolean(window.webkit && "
                             "window.webkit.messageHandlers && window.webkit.messageHandlers.jsBridge), "
                             "cookie: document.cookie, host: location.host}")
        self.check("the guest has none of this app's bridge or cookies", seen["bridge"] == "undefined"
                   and not seen["handler"] and "pw_home" not in seen["cookie"]
                   and seen["host"] == urllib.parse.urlsplit(self.pair.door.url).netloc, seen)
        log = self.wait("Home's page told it is hidden", self.log, lambda value: "away:true" in value, 10)
        self.check("Home's page stays loaded, told it is hidden", log[-1:] == ["away:true"], log)
        self.frame("02-guest-signin")

    def signin(self) -> None:
        """Velm refuses the first POST, receives one success under Home, and opens only when shown again."""
        self.js(True, "window.__pwForm = 'first'; return true")
        self.sign_in(WRONG)
        refusal = self.settle(lambda: self.ask(True, REFUSED), lambda value: bool(value) and value.get("enabled")
                              and value.get("said") == "Invalid password.", 30) or {}
        self.require("a wrong password is refused in place on Velm's own form, and said", self.logins() == [401]
                     and refusal.get("same_page") and refusal.get("enabled") and not refusal.get("interface")
                     and refusal.get("said") == "Invalid password.",
                     {"statuses": self.logins(), **refusal})
        self.guest_visible("Velm's same sign-in is still visible after rejection")
        self.delayed_login()
        self.guest_visible("Velm's native guest stays visible after signing in")
        statuses = self.logins()
        self.require("the right password answers JSON 200 and leaves Velm's form", statuses == [401, 200]
                     and self.js(True, "return !window.__pwForm && !document.querySelector('form.gate')"), statuses)
        self.until("Velm's identity and Home's way back", True,
                   "return !!document.querySelector('html[data-peer-here] .sidebar-head[data-peer-faces=home] [data-peer-home]')")
        seat = self.js(True, "const h = document.querySelector('.sidebar-head'); "
                             "const back = h.querySelector('[data-peer-home]'); "
                             "const name = h.querySelector('.nav-ouro .nav-ouro-name'); "
                             "const ava = h.querySelector('.nav-ouro .nav-ouro-ava'); "
                             "const image = ava && getComputedStyle(ava).backgroundImage; "
                             "const source = image && /^url\\([\"']?data:image\\/svg\\+xml,([^\"']+)[\"']?\\)$/.exec(image); "
                             "const svg = source && new DOMParser().parseFromString(decodeURIComponent(source[1]), 'image/svg+xml').documentElement; "
                             f"return {{face: ava?.getClientRects().length && ({FACE_PAINT})(svg), "
                             "back: back.getClientRects().length && back.getAttribute('aria-label'), "
                             "here: name?.textContent.trim(), host: location.host, "
                             "others: document.querySelectorAll('[data-peer-link]').length, url: location.href}")
        self.check("in Velm: its own Main and selected face, Home's way back, no faces of its own",
                   seat["back"] == "Back to Atlas" and seat["here"] == seat["host"]
                   == urllib.parse.urlsplit(self.pair.door.url).netloc and seat["face"] == self.chosen_face
                   and seat["others"] == 0 and "_ouro_visit" not in seat["url"] and "_ouro_guest" not in seat["url"], seat)
        self.frame("03-guest-main")
        self.d.extras(self)

    def delayed_login(self) -> None:
        marker = uuid.uuid4().hex
        self.js(True, WATCH_LOGIN % _js(marker))
        with self.pair.door.hold_response("POST", "/auth/login") as hold:
            self.sign_in(PASSWORD)
            self.require("Velm's second POST is waiting for its reply", hold.ready.wait(20)
                         and self.logins() == [401, None], self.logins())
            self.d.strip("home")
            self.home_again("the strip's Home while sign-in is pending")
            self.until("the login form was told it is away", True,
                       "return window.__pwLoginAway === true && window.__pwForm === 'first'")
            hold.release.set()
            self.until("the original hidden form read the success reply", True,
                       "return window.__pwForm === 'first' && window.__pwLoginAway === true && "
                       "window.__pwLogin?.[0] === 200 && window.__pwLogin[1] && !!document.querySelector('form.gate')")
            self.require("one success was read while Home stayed visible", self.logins() == [401, 200]
                         and self.d.surface()["home_visible"] and not self.d.surface()["shown"], self.logins())
        with self.pair.door.hold_response("GET", "/") as arrival:  # the arrival the held sign-in asks for when shown
            self.enter()
            ready = arrival.ready.wait(15)
            record = arrival.record or {}
            self.require("Velm's signed-in visit GET is waiting for its reply", ready and
                         urllib.parse.parse_qs(record.get("query", "")) == self.visit_query)
            self.d.strip("home")
            self.home_again("the strip's Home while the signed-in arrival is still pending")
            self.require("Home returned before any bytes of Velm's held GET were sent",
                         record["status"] is None and not arrival.expired.is_set())
        self.enter()  # a cancelled arrival may fetch again; the login POST must not repeat
        self.until("Velm's own interface after its sign-in", True, CONNECTED, 90)
        self.until("Velm's Main with its history", True, ON_MAIN % _js("Velm main seed 05"))
        self.require("Velm answered the held arrival GET with HTTP 200", record["status"] == 200)
        self.require("re-entry after the held arrival keeps the sign-in without a second credential submission",
                     self.js(True, f"return sessionStorage.getItem('pair-window-login-view') === {_js(marker)}")
                     and self.logins() == [401, 200], self.logins())

    def links(self) -> None:
        """One actual chat link and one JS-created same-origin popup, both from native pointer input."""
        own = self.pair.door.url + "/?peer-witness-popup=1"
        before = self.js(True, "window.__pwGuest = 'link-document'; return location.href")
        self.press(f'#chat-messages a[href="{self.pair.link_url}"][target="_blank"]', trusted=True)
        self.wait("the chat link handed to the OS browser callback", lambda: self.background.browsed)
        self.js(True, "const button = document.createElement('button'); button.id = 'pair-popup'; "
                      "button.textContent = 'Open sample link'; button.style.cssText = 'position:fixed;left:35%;top:30%;z-index:9999'; "
                      f"button.onclick = () => window.open({_js(own)}, '_blank', 'noopener'); document.body.append(button)")
        self.press("#pair-popup", trusted=True)
        self.wait("a second handoff from window.open", lambda: len(self.background.browsed) >= 2)
        self.require("the exact two clicked URLs were handed off without replacing the guest",
                     self.background.browsed == [self.pair.link_url, own] and
                     self.js(True, "if (window.__pwGuest !== 'link-document') return null; "
                                   "document.getElementById('pair-popup')?.remove(); return location.href") == before
                     and not any(row['query'] == 'peer-witness-popup=1' for row in self.pair.door.records))
        self.guest_visible("handing off a link leaves Velm visible in the original window")

    def download(self) -> None:
        self.click(True, '[data-nav-page="files"]')
        self.click(True, f'#page-files .files-entry[data-path="{FILE_NAME}"]')
        self.until("the seeded file preview and its Download button", True,
                   "return !!document.querySelector('#page-files #files-download:not([hidden])')?.getClientRects().length")
        before = len(self.pair.door.records)
        folder = self.d.work / "downloads"
        folder.mkdir()
        self.d.download(self, folder)
        saved = folder / FILE_NAME
        self.require("the exact file bytes landed after accepting the native choice",
                     self.settle(lambda: saved.is_file() and saved.read_bytes() == FILE_BYTES, timeout=20))
        reads = [row for row in self.pair.door.records[before:] if row["method"] == "GET"
                 and row["path"] == "/api/files/download" and row["status"] == 200
                 and urllib.parse.parse_qs(row["query"]).get("path") == [FILE_NAME]]
        self.require("the ordinary Files button fetched the seeded file from Velm", bool(reads), len(reads))
        self.open_main(True)

    def open_project(self) -> None:
        self.click(True, f'.nav-project-row[data-project-id="{PROJECT}"]')
        self.until("Velm's rendered project and its history", True, self.project_open)

    def guest(self) -> None:
        """A draft in Velm's Main and in its project, whose history Velm serves; nothing crosses either way."""
        self.type(True, "#chat-input", self.drafts["main"])
        self.open_project()
        self.type(True, self.project_input, self.drafts["project"])
        self.frame("04-guest-project")
        reads = [row for row in self.pair.door.records if row["path"] == "/api/chat/history"
                 and row["method"] == "GET" and row["status"] == 200
                 and urllib.parse.parse_qs(row["query"]).get("chat_id") == [self.pair.project_chat_id]]
        self.check("the open project's history is read through Velm's own door", bool(reads), len(reads))
        guest = self.js(True, "document.cookie = 'pw_guest=1; path=/; max-age=900'; return {home_draft: (() => {"
                              + STORED % _js(self.drafts["home"]) + "})(), home_rows: "
                              "document.body.textContent.includes('Atlas main seed'), origins: "
                              "localStorage.getItem('ouroboros.peer-ui.v1')}")
        home = self.js(False, "return {cookie: document.cookie, main: (() => {" + STORED % _js(self.drafts["main"])
                              + "})(), project: (() => {" + STORED % _js(self.drafts["project"]) + "})()}")
        self.check("nothing of Home is in the guest, nothing of the guest in Home", not guest["home_draft"]
                   and not guest["home_rows"] and guest["origins"] is None and "pw_guest" not in home["cookie"]
                   and not home["main"] and not home["project"], {"guest": guest, "home": home})

    def home_face(self) -> None:
        """The guest's own Home control (its page asks for its Home address) brings this window home."""
        before = len(self.pair.door.records)
        self.press(".sidebar-head [data-peer-home]")
        self.home_again("the guest's own Home control")
        asked = [row for row in self.pair.door.records[before:] if "_ouro_home" in row["query"]]
        self.evidence.facts["home_address_requests"] = len(asked)
        if self.d.HOME_STAYS_LOCAL:
            self.check("the Home address never reaches the guest's server", not asked, asked)

    def again(self) -> None:
        self.require("Velm's Project is still open before leaving", self.js(True, self.project_open))
        self.warm = uuid.uuid4().hex
        self.js(True, f"window.__pwGuest = {_js(self.warm)}; return true")
        panics = len(self.background.panics)
        self.d.strip("panic")
        self.check("the strip's Panic reaches this computer at once; Velm stays shown",
                   self.background.panics[panics:] == [PANIC] and self.d.surface()["shown"], self.background.panics)
        self.d.strip("home")
        self.home_again("the strip's Home")
        self.frame("05-home-returned")
        self.resume_drafts(warm=True)

    def reader_return(self) -> None:
        """Warm re-entry also clears a Main reader, even though there is no Project layer to close."""
        self.click(True, "#project-panel-close")
        marker = f"return !!document.querySelector({_js(PHOTO_VIEW + ' img')})?.naturalWidth"
        self.press("#chat-messages .chat-photo-open")
        self.until("the real Main photo reader decoded its picture", True, marker)
        self.frame("08-guest-file-reader")
        self.return_without_overlay("the photo reader", PHOTO_VIEW)
        self.frame("09-guest-main-returned")

    def project_prompt(self) -> None:
        self.press("#nav-projects-add", trusted=True)
        self.until("the real New project prompt over Velm's Main", True,
                   "return !!document.querySelector('.new-project-dialog [data-np-name]')?.getClientRects().length")
        self.return_without_overlay("the New project prompt", ".new-project-backdrop")
        self.require("closing the prompt did not create a project", not any(
            row["method"] == "POST" and row["path"] == "/api/projects" for row in self.pair.door.records))

    def return_without_overlay(self, what: str, selector: str) -> None:
        self.d.strip("home")
        self.home_again(f"the strip's Home with {what} open")
        self.enter()
        self.until(f"the same Velm Main and draft without {what} (no reload or Main click)", True,
                   f"if (document.querySelector({_js(selector)}) || "
                   f"window.__pwGuest !== {_js(self.warm)} || "
                   f"document.querySelector('#chat-input')?.value !== {_js(self.drafts['main'])}) return false; "
                   + ON_MAIN % _js("Velm main seed 05"))
        self.guest_visible(f"Velm is visible after leaving {what}")

    def resume_drafts(self, *, warm: bool) -> None:
        visit = "warm re-entry" if warm else "re-entry after guest replacement"
        self.enter()
        self.until(f"Velm's Main on {visit}, without pressing Main", True,
                   "if (document.querySelector('#project-panel.open')) return false; "
                   + ON_MAIN % _js("Velm main seed 05"), 90)
        self.guest_visible(f"Velm is visible on {visit}")
        self.require(f"{visit} restored the expected document and kept the original sign-in",
                     self.js(True, "return window.__pwGuest === " + (_js(self.warm) if warm else "undefined")
                             + " && !document.querySelector('form.gate')") and self.logins() == [401, 200])
        for name, selector in (("main", "#chat-input"), ("project", self.project_input)):
            if name == "project":
                self.open_project()
            value = self.settle(lambda: self.ask(True, VALUE % _js(selector)),
                                lambda text: text == self.drafts[name], 15)
            self.require(f"{visit} restores Velm's {name} draft to its textbox", value == self.drafts[name], value)

    def notification(self) -> None:
        """A clicked notification (``Background.open_notification``) returns home first, then opens its target."""
        from ouroboros import launcher_background

        self.js(False, "const real = window.ouroNotifications; window.ouroNotifications = {activate: (token) => "
                       "{ window.__pw.log.push('activate:' + token); return Boolean(real && real.activate(token)); }}; "
                       "return true")
        self.enter()
        self.until("Velm shown", True, CONNECTED, 60)
        opened = self.background.opened
        launcher_background.Background.open_notification(self.background, NOTIFICATION)
        self.shown(False)
        target = f"activate:{NOTIFICATION}"
        log = self.wait("the notification's target", self.log, lambda value: target in value, 15)
        tail = log[len(log) - 1 - log[::-1].index("away:true"):] if "away:true" in log else log
        first = [entry for entry in tail if entry in ("away:false", target)][:1]
        self.check("a clicked notification returns home before it opens its target", first == ["away:false"]
                   and target in tail and self.background.opened == opened + 1,
                   {"log": tail, "window_opened": self.background.opened})
        self.home_again("a clicked notification")

    def wrong_address(self) -> None:
        answer = self.call(self.pair.wrong.url) or {}
        if answer.get("confirm_replace") is True:
            # This explicit test choice is only for replacing an isolated guest with an incorrect fixture address.
            answer = self.call(self.pair.wrong.url, confirmed=True) or {}
        status = self.wait("the wrong installation's native error", self.d.surface,
                           lambda s: MISMATCH in s["status"], 60)
        answered = any(row["method"] == "GET" and row["path"] == "/" and row["status"] == 200
                       for row in self.pair.wrong.records)
        self.require("another installation is named and hidden behind the visit strip", answer.get("ok") is True
                     and answered and status["shown"] and not status["guest_visible"] and not status["home_visible"],
                     {"answered": answered, **status})
        self.frame("06-wrong-address")
        self.d.strip("home")
        self.home_again("Home from a wrong address")

    def unreachable(self) -> None:
        """An address nothing answers: said in the strip; Panic and Home still answer."""
        answer = self.call(self.pair.unreachable) or {}
        status = self.settle(lambda: self.d.surface()["status"], lambda text: UNREACHABLE in text, 60)
        self.check("an address nothing answers is said", answer.get("ok") is True
                   and UNREACHABLE in status, {"answer": answer, "status": status})
        self.frame("07-unreachable")
        panics = len(self.background.panics)
        self.d.strip("panic")
        self.check("Panic still reaches this computer after a failed visit", self.background.panics[panics:] == [PANIC],
                   self.background.panics)
        self.d.strip("home")
        self.home_again("Home from a failed visit")

    def stored(self) -> None:
        self.resume_drafts(warm=False)
        self.d.strip("home")
        self.home_again("Home at the end")
        self.require("the journey never repeats Velm's login POST", self.logins() == [401, 200], self.logins())


# -- one run -------------------------------------------------------------------------------------------------------
def run(evidence: Evidence, driver: Callable[..., Any]) -> tuple[bool, str]:
    """Start the pair, open the window over Home and drive the journey; stop the pair whatever happened, a stop
    not confirmed being a failed check. The journey's (finished, error)."""
    evidence.step = "webview-import"
    import webview

    evidence.step = "scratch"
    from ouroboros.test_environment import default_temp_parent

    work = pathlib.Path(tempfile.mkdtemp(prefix="pw", dir=os.environ.get("OUROBOROS_TEST_TEMP_ROOT")
                                         or default_temp_parent()))  # short: AF_UNIX paths below the cores' temp
    evidence.step = "pair"
    pair = Pair(work)
    try:
        pair.start()
        from ouroboros import launcher_peer

        evidence.step = "window"
        background = Background(pair.home.port)
        window = webview.create_window("Ouroboros", f"{pair.home.url}/?{launcher_peer.DESKTOP_MARK}",
                                       js_api=bridge(background), width=1100, height=760,
                                       min_size=getattr(driver, "MIN_SIZE", (800, 520)))
        background.window = window
        native = driver(window, evidence, work)
        webview.start(Journey(native, pair, background, evidence).run, private_mode=False,
                      storage_path=str(work / "primary"), **native.START)
    finally:
        problems = pair.close()
        evidence.facts["pair"] = pair.facts() | {"stop_problems": problems}
        evidence.check("both installations, their doors and the model stub stopped", not problems, problems,
                       phase="stop")
    return evidence.result or (False, "the window closed before the journey ended")


def main(argv: list[str] | None, doc: str, driver: Callable[..., Any], evidence_type: type,
         refusal: Callable[[str, Mapping[str, str], bool], str]) -> int:
    args = arguments(argv, doc)
    evidence = evidence_type(args.evidence_dir)
    evidence.out.mkdir(parents=True, exist_ok=True)
    reason = refusal(sys.platform, os.environ, args.disposable_runner)
    if reason:
        evidence.write(finished=False, error=reason)
        print(reason, file=sys.stderr)
        return 2

    def cut_off() -> None:  # the cores die with this process (their containers' lifeline)
        if evidence.final is None:
            error = f"FAIL [{evidence.step}] TimeoutError"
            evidence.final = evidence.write(finished=False, error=error)
            print(error, file=sys.stderr, flush=True)
            os._exit(2)

    timer = threading.Timer(args.timeout, cut_off)
    timer.daemon = True
    timer.start()
    try:
        finished, error = run(evidence, driver)
    except Exception as exc:  # the pair or the window never came up: say why
        finished, error = False, failure_line(evidence.step, exc)
    finally:
        timer.cancel()
    evidence.final = status = evidence.write(finished=finished, error=error)
    if status:
        print(error or f"FAIL [{evidence.step}] {'MissingFrames' if status == 3 else 'IncompleteChecks'}",
              file=sys.stderr, flush=True)
    print(json.dumps({"ok": status == 0, "status": status,
                      "evidence": str(evidence.out / f"{evidence.witness}.json")}), flush=True)
    return status
