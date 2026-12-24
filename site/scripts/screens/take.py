"""Take the user guide's screens again: the product's own web/ front end on invented data, frozen as markup.

    python site/scripts/screens/take.py                         every screen that has a recipe
    python site/scripts/screens/take.py set main/morning        only these parts or screens
        --web DIR    the front end to show (default: web/ of this checkout)
        --look DIR   also write a PNG of every screen there, to look at
        --dry        take and compare, write nothing into the site
        --jobs N     browsers at a time (default: 3)

No account, model or network: every request of the page is answered here, on a private port, from site/guide/screens.
site/guide/README.md explains the recipes. Needs Playwright's Chromium, or one named by OUROBOROS_UI_BROWSER_EXECUTABLE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from playwright.sync_api import Error, TimeoutError, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store  # noqa: E402

RECIPES = store.SITE / "guide" / "screens"
FREEZE = (Path(__file__).resolve().parent / "freeze.js").read_text(encoding="utf-8")
ORIGIN = "http://guide.localhost"
DAY = "2026-12-16"
DEVICES = {
    "desk": {"viewport": {"width": 1120, "height": 760}},
    "phone": {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True},
}
# What a file is called to the browser, the same on every machine.
KINDS = mimetypes.MimeTypes()
for end, kind in {".js": "text/javascript", ".webp": "image/webp", ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}.items():
    KINDS.add_type(kind, end)
CONTROLS = "button, a, label, summary, [role=button], [role=tab], [role=radio], [role=menuitem], [role=menuitemradio]"

# The page's clock stands at 08:20 of the invented day and its random numbers repeat: a second run draws the same picture.
# Inside an animation frame the clock does run, or the charts would never finish drawing themselves.
SAME_EACH_TIME = """(kept) => {
  const now = Date.parse("%sT08:20:00Z"), Real = Date, frame = window.requestAnimationFrame;
  let drawing = false;
  const time = () => now + (drawing ? Math.round(performance.now()) : 0);
  window.Date = class extends Real { constructor(...at) { super(...(at.length ? at : [time()])); } static now() { return time(); } };
  window.requestAnimationFrame = (draw) => frame((at) => { drawing = true; try { draw(at); } finally { drawing = false; } });
  let turn = 1;
  Math.random = () => (turn = (turn * 48271) %% 2147483647) / 2147483647;
  crypto.randomUUID = () => `00000000-0000-4000-8000-${String((turn += 1)).padStart(12, "0")}`;
  crypto.getRandomValues = (list) => { for (const at of list.keys()) list[at] = 256 * Math.random(); return list; };
  if (navigator.mediaDevices) navigator.mediaDevices.enumerateDevices = async () => []; // never the microphones of this very computer
  for (const [name, value] of Object.entries(kept)) localStorage.setItem(name, typeof value === "string" ? value : JSON.stringify(value));
  Object.defineProperty(Notification, "permission", { get: () => "granted" });
  Object.defineProperty(navigator, "platform", { get: () => "MacIntel" }); // the names of the keys, whatever computer this is
  const ask = window.fetch;
  window.asked = 0; // requests still under way
  window.fetch = async (...about) => { window.asked += 1; try { return await ask(...about); } finally { window.asked -= 1; } };
}""" % DAY
# Resolves when nothing is under way and the page has not changed for a while.
SETTLED = """(quiet) => new Promise((done) => {
  const began = performance.now();
  let changed = began;
  const watch = new MutationObserver(() => { changed = performance.now(); });
  watch.observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
  const look = setInterval(() => {
    const now = performance.now();
    if (window.asked) changed = now;
    if (now - changed < quiet && now - began < 6000) return;
    clearInterval(look);
    watch.disconnect();
    done();
  }, 25);
})"""


# The middle of a control scrolled into sight, and whether a press there reaches it.
SPOT = """(control, block) => {
  control.scrollIntoView({ block, inline: "nearest", behavior: "instant" });
  const box = control.getBoundingClientRect(), x = box.x + box.width / 2, y = box.y + box.height / 2, top = document.elementFromPoint(x, y);
  return [x, y, Boolean(top) && (control.contains(top) || top.contains(control))];
}"""


def said(value: object, lang: str, names: dict[str, str]) -> object:
    """A recipe in one language: {"ru": ..., "en": ...} becomes its side, {version} and {next} what they stand for."""
    if isinstance(value, dict) and value.keys() == {"ru", "en"}:
        value = value[lang]
    if isinstance(value, dict):
        return {key: said(item, lang, names) for key, item in value.items()}
    if isinstance(value, list):
        return [said(item, lang, names) for item in value]
    if isinstance(value, str):
        for name, word in names.items():
            value = value.replace(f"{{{name}}}", word)
    return value


def versions(web: Path) -> dict[str, str]:
    """The version of this front end and the one that would come after it."""
    version = (web.resolve().parent / "VERSION").read_text(encoding="utf-8").strip().split("-")[0]
    major, minor, patch = version.split(".")
    return {"version": version, "next": f"{major}.{minor}.{int(patch) + 1}"}


def moment(at: str) -> str:
    """ "8:02" or "8:02:20" of the invented day as the server writes it."""
    hours, minutes, seconds = (at.split(":") + ["0"])[:3]
    return f"{DAY}T{int(hours):02d}:{minutes}:{int(seconds):02d}Z"


class Install:
    """The invented installation behind one page."""

    def __init__(self, web: Path, *layers: dict) -> None:
        self.web = web.resolve()
        self.state = {key: value for layer in layers for key, value in layer.get("state", {}).items()}
        self.answers = {key: value for layer in layers for key, value in layer.get("answers", {}).items()}
        self.rooms = {key: value for layer in layers for key, value in layer.get("rooms", {}).items()}
        self.talk = {key: value for layer in layers for key, value in layer.get("talk", {}).items()}
        self.kept = {key: value for layer in layers for key, value in layer.get("kept", {}).items()}
        self.online = True
        self.begun = False
        self.unanswered: set[str] = set()

    def room(self, chat: str) -> dict:
        """One page of a room's history. A row is {"you" | "ouroboros": words, "at": "8:02", ...what else it carries} or a name from "talk"."""
        rows = []
        for number, row in enumerate(self.rooms.get(chat, []), 1):
            row = dict(self.talk[row] if isinstance(row, str) else row)
            role, text = ("user", row.pop("you")) if "you" in row else ("assistant", row.pop("ouroboros"))
            rows.append({"history_id": f"chat:{number}", "history_position": number, "chat_id": int(chat), "role": role, "text": text,
                         "ts": moment(row.pop("at")), **({"markdown": True} if role == "assistant" else {}), **row})
        chain = {"chain": f"f{chat}", "from": 0, "to": len(rows), "gaps": []}
        return {"messages": rows, "chat_id": int(chat), "window": {"complete": True, "truncated_by": []}, "has_more": False,
                "page_cursor": f"r{chat}", "visible_revision": f"r{chat}-{len(rows)}",
                "coverage": {"v": 1, "view": f"room-{chat}", "upper": {"chat": len(rows)}, "spans": {"chat": chain, "progress": None}}}

    def earlier(self) -> dict:
        """The state a moment ago: each room was finishing a request, so its Context capsule knows what was sent."""
        request = {"applied": "max", "ledger_state": "settled", "task_attempt": 1, "attempt_id": "1", "observed_at": moment("8:19")}
        works = [{"activity_id": f"earlier-{chat}", "task_id": f"earlier-{chat}", "chat_id": int(chat), "kind": "managed_task",
                  "phase": "working", "task_attempt": 1, "context_attempt": request} for chat in sorted({"1", *self.rooms})]
        return {**self.state, "active_chat_activities": [*self.state.get("active_chat_activities", []), *works]}

    def answer(self, method: str, url: str) -> tuple[int, str, bytes] | None:
        """Status, type and body of an answer; None when the connection is down."""
        address = urlsplit(url)
        path, query = unquote(address.path), parse_qs(address.query)
        if path == "/onboarding":
            facts = json.loads((self.web / "tests" / "fixtures" / "onboarding_bootstrap.json").read_text(encoding="utf-8"))
            page = (self.web / "onboarding_template.html").read_text(encoding="utf-8")
            return 200, "text/html", page.replace("__ONBOARDING_BOOTSTRAP__", json.dumps(facts).replace("<", "\\u003c")).encode()
        if path.startswith("/skills/"):
            return self.file(self.web.parent / "skills", path.removeprefix("/skills/"))
        if not path.startswith("/api/"):
            return self.file(self.web, path.removeprefix("/onboarding").removeprefix("/static/").lstrip("/") or "index.html")
        if not self.online:
            return None
        key = path if method == "GET" else f"{method} {path}"
        if key == "/api/chat/history":
            found = self.room(query.get("chat_id", ["1"])[0])
        elif key == "/api/state":
            found = self.state if self.begun else self.earlier()
        elif key == "/api/projects":
            found = {"projects": self.state["projects"]}
        else:
            if key not in self.answers:
                self.unanswered.add(key)
            found = self.answers.get(key, {})
        if found is None:
            return 204, "text/plain", b""
        if found.keys() == {"file"}:
            return self.file(RECIPES, found["file"])
        if key == "/api/claudexor/status" and query.get("view") == ["quota"]:  # this view leaves the catalogue unread
            found = {**found, "view": "quota", "reads": {**found["reads"], "catalog": "not_read"}}
        return 200, "application/json", json.dumps(found, ensure_ascii=False).encode()

    def file(self, folder: Path, name: str) -> tuple[int, str, bytes]:
        path = (folder / name).resolve()
        if not path.is_file() or folder.resolve() not in path.parents:
            return 404, "text/plain", b""
        return 200, KINDS.guess_type(path.name)[0] or "application/octet-stream", path.read_bytes()


class Server(ThreadingHTTPServer):
    """Answers one browser for the installation whose page is open now; the browser knows it as ORIGIN."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.install: Install | None = None
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def handle_error(self, request, client_address) -> None:
        pass  # a page that closes does not wait for its answers


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        install = self.server.install
        try:
            found = install.answer(self.command, self.path)
        except Exception as error:  # a mistake in the recipe: the page gets no answer, the maintainer reads which
            install.unanswered.add(f"{urlsplit(self.path).path}: {error!r}")
            found = 500, "text/plain", b""
        if found is None:
            self.close_connection = True
            return
        status, kind, body = found
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8" if kind.startswith("text/") else kind)
        self.send_header("Content-Length", str(len(body)))
        # the front end itself does not change during a run: the browser keeps it from page to page
        self.send_header("Cache-Control", "no-store" if self.path.startswith(("/api/", "/onboarding?")) else "max-age=86400")
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = reply

    def log_message(self, *words) -> None:
        pass


class Page:
    """One open page of the product and the few things a recipe can ask of it."""

    def __init__(self, context, install: Install, device: str, screen: dict) -> None:
        self.install, self.phone, self.sockets, self.faults = install, device == "phone", [], []
        theme, self.focus = screen.get("theme", "light"), screen.get("focus", False)
        width, height = screen.get("size", {}).get(device) or DEVICES[device]["viewport"].values()
        self.page = context.new_page()
        context.new_cdp_session(self.page).send("Storage.clearDataForOrigin", {"origin": ORIGIN, "storageTypes": "all"})  # what the page before has left
        self.page.set_default_timeout(20000)
        self.page.on("pageerror", lambda error: self.faults.append(str(error).split("\n")[0]))
        self.page.set_viewport_size({"width": width, "height": height})
        self.page.emulate_media(color_scheme="dark" if theme == "dark" else "light", reduced_motion="reduce")
        self.page.route_web_socket("**/*", self.socket)
        self.page.add_init_script(f"({SAME_EACH_TIME})({json.dumps({'ouroboros.theme': theme, **install.kept})});")
        if self.phone:
            self.page.add_init_script(Path(__file__).with_name("telegram.js").read_text(encoding="utf-8"))
        self.page.goto(ORIGIN + screen.get("open", "/"), wait_until="domcontentloaded")
        self.page.wait_for_selector(screen.get("ready", "#chat-input"))
        self.settle(500)
        self.remember()

    def remember(self) -> None:
        """Let the page see its rooms a moment ago and then now."""
        for begun in (False, True):
            self.install.begun = begun
            self.reread()

    def reread(self) -> None:
        """An open page reads the state again every few seconds; here, at once."""
        self.page.evaluate("() => document.dispatchEvent(new Event('visibilitychange'))")
        self.settle()

    def socket(self, socket) -> None:
        if not self.install.online:
            socket.close()
            return
        self.sockets.append(socket)
        socket.on_message(lambda message: None)

    def settle(self, quiet: int = 300) -> None:
        self.page.evaluate(SETTLED, quiet)

    def find(self, where: str):
        """The first visible one of a CSS selector, or of text:Words, the controls with exactly these words."""
        if not where.startswith("text:"):
            return self.page.locator(where).filter(visible=True).first
        exactly = re.compile(rf"^\s*{re.escape(where.removeprefix('text:'))}\s*$")
        return self.page.locator(CONTROLS).filter(visible=True, has_text=exactly).first

    def do(self, step: list) -> None:
        name, *rest = step
        if not hasattr(self, f"do_{name}"):
            raise Error("there is no such step")
        getattr(self, f"do_{name}")(*rest)
        self.settle()

    def spot(self, where: str) -> tuple[float, float]:
        """Where to press a control. Playwright's own click scrolls another way at each new try: the picture would be a matter of luck."""
        control = self.find(where)
        try:
            control.wait_for()
        except TimeoutError:
            raise Error("nothing visible on the page fits it") from None
        for block in ("nearest", "center"):
            x, y, free = control.evaluate(SPOT, block)
            if free:
                return x, y
        raise Error("something covers it")

    def do_tap(self, where: str) -> None:
        press = self.page.touchscreen.tap if self.phone else self.page.mouse.click
        press(*self.spot(where))

    def do_nav(self) -> None:
        """The list of rooms and pages: always there on a computer, behind a button on a phone."""
        if self.phone:
            self.do_tap('[aria-label*="Open navigation"]')

    def do_room(self, project: str) -> None:
        self.do_nav()
        self.do_tap(f'.nav-project-row[data-project-id="{project}"]')
        self.settle()
        self.remember()

    def do_fill(self, where: str, words: str) -> None:
        self.find(where).fill(words)

    def do_hover(self, where: str) -> None:
        if not self.phone:
            self.page.mouse.move(*self.spot(where))

    def do_menu(self, where: str) -> None:
        """The menu of a message or a card: the right button, a long press on a phone."""
        x, y = self.spot(where)
        if not self.phone:
            return self.page.mouse.click(x, y, button="right")
        finger = self.page.context.new_cdp_session(self.page)
        finger.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
        self.page.wait_for_timeout(700)
        return finger.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})

    def do_select(self, words: str) -> None:
        """Select words of a message as a reader does with the mouse."""
        found = self.page.evaluate("""(words) => {
          const texts = document.createTreeWalker(document.querySelector("#chat-messages"), NodeFilter.SHOW_TEXT);
          while (texts.nextNode()) {
            const at = texts.currentNode.data.indexOf(words);
            if (at < 0) continue;
            getSelection().setBaseAndExtent(texts.currentNode, at, texts.currentNode, at + words.length);
            document.dispatchEvent(new Event("selectionchange"));
            return true;
          }
        }""", words)
        if not found:
            raise Error("no message says this in one piece")

    def do_attach(self, *files: dict) -> None:
        """Files for the composer: {"name", "file": one of the recipes' folder} or {"name", "size"} where only the size shows."""
        self.page.locator('#page-chat input[type="file"]').first.set_input_files([
            {"name": file["name"], "mimeType": KINDS.guess_type(file["name"])[0] or "application/octet-stream",
             "buffer": (RECIPES / file["file"]).read_bytes() if "file" in file else bytes(file["size"])} for file in files])

    def do_key(self, keys: str) -> None:
        self.page.keyboard.press(keys)

    def do_top(self, where: str) -> None:
        """Bring something to the top of the column it stands in."""
        self.find(where).evaluate("(element) => element.scrollIntoView({ block: 'start' })")

    def do_end(self) -> None:
        """The feed of the chat, scrolled to its last message."""
        self.page.evaluate("() => { const feed = document.querySelector('#chat-messages'); feed.scrollTop = feed.scrollHeight; }")

    def do_run(self, script: str) -> None:
        self.page.evaluate(script)

    def do_wait(self, seconds: float) -> None:
        self.page.wait_for_timeout(1000 * seconds)

    def do_offline(self) -> None:
        self.install.online = False
        for socket in self.sockets:
            socket.close()
        self.page.wait_for_timeout(5000)

    def freeze(self) -> dict:
        if not self.focus:
            self.page.evaluate("() => document.activeElement?.blur()")
        if not self.phone:
            self.page.mouse.move(0, 0)
        self.reread()
        return self.page.evaluate(FREEZE)


def sheet(rules: dict[str, dict]) -> list[str]:
    """The rules of one window size in the order of the product's own style sheets, animations that nothing uses left out."""
    kept = [rules[at] for at in sorted(rules)]
    words = " ".join(rule["text"] for rule in kept if "frames" not in rule)
    texts = []
    for rule in kept:
        if "frames" in rule and rule["frames"] not in words:
            continue
        texts.append("".join(f"{wrap}{{" for wrap in rule["wraps"]) + rule["text"] + "}" * len(rule["wraps"]))
    return texts


def recipes(wanted: list[str]) -> dict[str, dict]:
    """{part: recipe} with only the asked screens in it."""
    found = {}
    for path in sorted(RECIPES.glob("*.json")):
        part = json.loads(path.read_text(encoding="utf-8"))
        if path.stem == "world":
            continue
        screens = {name: {**part["screens"].get(screen.get("like"), {}), **screen} for name, screen in part["screens"].items()
                   if not wanted or path.stem in wanted or f"{path.stem}/{name}" in wanted}
        if screens:
            found[path.stem] = {**part, "screens": screens}
    return found


def take(server: Server, context, options, world: dict, part: str, recipe: dict, device: str, lang: str) -> tuple[dict, dict, list[str]]:
    """The asked screens of a part on one device in one language: {name: screen}, {window size: rules} and what went wrong."""
    taken, rules, wrong = {}, {}, []
    names = versions(options.web)
    for name, screen in recipe["screens"].items():
        if device not in screen.get("devices", DEVICES):
            continue
        layers = [said(layer, lang, names) for layer in (world, recipe, screen)]
        label, install, page, step = f"{part}/{name} {device} {lang}", Install(options.web, *layers), None, "opening"
        server.install = install
        try:
            page = Page(context, install, device, {**layers[1], **layers[2]})
            for step in layers[2]["do"]:
                page.do(step)
            frozen = page.freeze()
            if options.look:
                page.page.screenshot(path=options.look / f"{part}-{name}-{device}-{lang}.png")
        except Exception as error:  # one screen's recipe does not cost the others
            wrong.append(f"{label}, {json.dumps(step, ensure_ascii=False)}: {str(error).split('Call log')[0].strip()[:200]}")
            continue
        finally:
            for open_page in context.pages:
                open_page.close()
        faults = [f"{label}: page error: {fault}" for fault in page.faults[:2]]
        faults += [f"{label}: no answer for {key}" for key in sorted(install.unanswered)]
        if faults:  # its old picture stays
            wrong += faults
            continue
        size = f"{frozen['w']}x{frozen['h']}"
        rules.setdefault(size, {}).update({(rule["at"], rule["text"]): rule for rule in frozen.pop("rules")})
        taken[name] = {"w": frozen["w"], "h": frozen["h"], "cls": size,
                       "html": frozen["html"], "bodyAttrs": frozen["bodyAttrs"], "body": frozen["body"]}
    return taken, rules, wrong


def work(jobs: list, done: list, options, world: dict) -> None:
    """One browser that takes one part after another until none is left."""
    server = Server()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("OUROBOROS_UI_BROWSER_EXECUTABLE") or None,
            args=[f"--host-resolver-rules=MAP guide.localhost 127.0.0.1:{server.server_port}, MAP * ~NOTFOUND"])
        contexts = {device: browser.new_context(**shape, device_scale_factor=2, locale="en-US", timezone_id="UTC", service_workers="block")
                    for device, shape in DEVICES.items()}
        while True:
            try:
                part, recipe, device, lang = jobs.pop()
            except IndexError:
                break
            done.append((f"{part}-{device}", lang, *take(server, contexts[device], options, world, part, recipe, device, lang)))
            print(f"  {part} {device} {lang}", flush=True)
        browser.close()
    server.shutdown()


def by_language(file: dict) -> dict[str, dict]:
    """Every screen of a file for each language, whether it is stored for both at once or not."""
    return {lang: {**file["scenes"].get("any", {}), **file["scenes"].get(lang, {})} for lang in ("en", "ru")}


def looks(file: dict) -> dict:
    """What a reader sees: a screen with its rules, however the file stores them."""
    return {(lang, name): ({**screen, "cls": ""}, file["css"][screen["cls"]])
            for lang, named in by_language(file).items() for name, screen in named.items()}


def merge(file: dict, taken: dict, sheets: dict) -> list[str]:
    """Put the taken screens, {language: {name: screen}}, into their file; returns the names of those that look different."""
    before, screens = looks(file), by_language(file)
    # Screens that were not taken now keep the sheet of their own day; the new ones share it if it has all their rules.
    kept = {screen["cls"] for lang, named in screens.items() for name, screen in named.items() if name not in taken.get(lang, {})}
    names = {}
    for size, rules in sheets.items():
        names[size] = size
        if size in kept and set(rules) <= set(file["css"][size]):
            continue
        if size in kept:
            names[size] = f"{size}-{hashlib.sha256(''.join(rules).encode()).hexdigest()[:4]}"
        file["css"][names[size]] = rules
    for lang, named in taken.items():
        screens[lang].update({name: {**screen, "cls": names[screen["cls"]]} for name, screen in named.items()})
    same = {name for name, screen in screens["en"].items() if screen == screens["ru"].get(name)}  # nothing on them is translated
    file["scenes"] = {"any": {name: screens["en"][name] for name in sorted(same)},
                      **{lang: {name: named[name] for name in sorted(named.keys() - same)} for lang, named in screens.items()}}
    used = {screen["cls"] for named in file["scenes"].values() for screen in named.values()}
    file["css"] = {name: rules for name, rules in file["css"].items() if name in used}
    return sorted({name for (lang, name), look in looks(file).items() if look != before.get((lang, name))})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("wanted", nargs="*", metavar="PART[/SCREEN]")
    parser.add_argument("--web", type=Path, default=store.SITE.parent / "web")
    parser.add_argument("--look", type=Path)
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    options = parser.parse_args()
    if options.look:
        options.look.mkdir(parents=True, exist_ok=True)
    world = json.loads((RECIPES / "world.json").read_text(encoding="utf-8"))
    jobs = [(part, recipe, device, lang) for part, recipe in recipes(options.wanted).items() for device in DEVICES for lang in ("en", "ru")]
    done: list = []
    with ThreadPoolExecutor(options.jobs) as pool:
        for worker in [pool.submit(work, jobs, done, options, world) for _ in range(min(options.jobs, len(jobs)))]:
            worker.result()
    files, pool_of_rules = store.read()
    for name in sorted({name for name, *_ in done}):
        mine = [entry for entry in done if entry[0] == name]
        rules: dict = {}
        for _, _, _, found, _ in mine:
            for size, more in found.items():
                rules.setdefault(size, {}).update(more)
        taken = {lang: screens for _, lang, screens, _, _ in mine if screens}
        if taken:
            changed = merge(files.setdefault(name, {"css": {}, "scenes": {}}), taken, {size: sheet(found) for size, found in rules.items()})
            print(f"{name}: {len({screen for named in taken.values() for screen in named})} taken, changed: {', '.join(changed) or 'none'}")
    if not options.dry:
        print("files written:", ", ".join(store.write(files, pool_of_rules)) or "none")
    wrong = sorted(line for *_, lines in done for line in lines)
    print("\n".join(["", "WRONG:", *wrong]) if wrong else "nothing went wrong")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
