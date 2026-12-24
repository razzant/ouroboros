"""Take the user guide's screens again: the product's own web/ front end on invented data, frozen as markup.

    python site/scripts/screens/take.py                  every part that has a recipe
    python site/scripts/screens/take.py set main         only these parts
    python site/scripts/screens/take.py main/morning     try one screen: nothing is written, a part goes in whole
        --look DIR   also write a PNG of every screen there, to look at
        --dry        take and compare, write nothing into the site
        --jobs N     browsers at a time (default: 3)

No account, model or network: every request of the page is answered here, on a private port, from site/guide/screens.
site/guide/README.md explains the recipes. Needs Playwright's Chromium, or one named by OUROBOROS_UI_BROWSER_EXECUTABLE.
"""
from __future__ import annotations

import argparse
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
WEB = store.SITE.parent / "web"
STILL, TELEGRAM, FREEZE = ((Path(__file__).resolve().parent / name).read_text(encoding="utf-8") for name in ("still.js", "telegram.js", "freeze.js"))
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


def versions() -> dict[str, str]:
    """The version of the front end and the one that would come after it."""
    version = (WEB.parent / "VERSION").read_text(encoding="utf-8").strip().split("-")[0]
    major, minor, patch = version.split(".")
    return {"version": version, "next": f"{major}.{minor}.{int(patch) + 1}"}


def moment(at: str) -> str:
    """ "8:02" or "8:02:20" of the invented day as the server writes it."""
    hours, minutes, seconds = (at.split(":") + ["0"])[:3]
    return f"{DAY}T{int(hours):02d}:{minutes}:{int(seconds):02d}Z"


class Install:
    """The invented installation behind one page."""

    def __init__(self, *layers: dict) -> None:
        self.state = {key: value for layer in layers for key, value in layer.get("state", {}).items()}
        self.answers = {key: value for layer in layers for key, value in layer.get("answers", {}).items()}
        self.rooms = {key: value for layer in layers for key, value in layer.get("rooms", {}).items()}
        self.talk = {key: value for layer in layers for key, value in layer.get("talk", {}).items()}
        self.kept = {key: value for layer in layers for key, value in layer.get("kept", {}).items()}
        self.begun = False
        self.given = 0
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

    def answer(self, method: str, url: str) -> tuple[int, str, bytes]:
        """Status, type and body of an answer."""
        address = urlsplit(url)
        path, query = unquote(address.path), parse_qs(address.query)
        if path == "/onboarding":
            facts = json.loads((WEB / "tests" / "fixtures" / "onboarding_bootstrap.json").read_text(encoding="utf-8"))
            page = (WEB / "onboarding_template.html").read_text(encoding="utf-8")
            return 200, "text/html", page.replace("__ONBOARDING_BOOTSTRAP__", json.dumps(facts).replace("<", "\\u003c")).encode()
        if path.startswith("/skills/"):
            return self.file(WEB.parent / "skills", path.removeprefix("/skills/"))
        if not path.startswith("/api/"):
            return self.file(WEB, path.removeprefix("/onboarding").removeprefix("/static/").lstrip("/") or "index.html")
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
        if isinstance(found, dict) and found.keys() == {"file"}:
            return self.file(RECIPES, found["file"])
        if key == "/api/claudexor/status" and query.get("view") == ["quota"]:  # this view leaves the catalogue unread
            found = {**found, "view": "quota", "reads": {**found["reads"], "catalog": "not_read"}}
        return 200, "application/json", json.dumps(found, ensure_ascii=False).encode()

    def file(self, folder: Path, name: str) -> tuple[int, str, bytes]:
        path = (folder / name).resolve()
        if not path.is_file() or folder.resolve() not in path.parents:
            self.unanswered.add(f"{name}: there is no such file")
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
        status, kind, body = found
        install.given += 1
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
        self.install, self.phone, self.faults = install, device == "phone", []
        theme, self.focus = screen.get("theme", "light"), screen.get("focus", False)
        width, height = screen.get("size", {}).get(device) or DEVICES[device]["viewport"].values()
        self.page = context.new_page()
        context.new_cdp_session(self.page).send("Storage.clearDataForOrigin", {"origin": ORIGIN, "storageTypes": "all"})  # what the page before has left
        self.page.set_default_timeout(5000)
        self.page.set_default_navigation_timeout(60000)
        self.page.on("pageerror", lambda error: self.faults.append(str(error).split("\n")[0]))
        self.page.set_viewport_size({"width": width, "height": height})
        self.page.emulate_media(color_scheme="dark" if theme == "dark" else "light", reduced_motion="reduce")
        facts = {"now": f"{DAY}T08:20:00Z", "kept": {"ouroboros.theme": theme, **install.kept}}
        self.page.add_init_script(f"({STILL})({json.dumps(facts)});" + (TELEGRAM if self.phone else ""))
        self.page.goto(ORIGIN + screen.get("open", "/"), wait_until="domcontentloaded")
        self.settle()
        self.find(screen.get("ready", "#chat-input")).wait_for()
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

    def settle(self) -> None:
        """Until nothing happens on the page any more and it has asked for nothing more, a module of a skill for instance."""
        for _ in range(40):
            given = self.install.given
            if not self.page.evaluate("() => taking.rest()"):
                break
            if given == self.install.given:
                return
        raise Error("the page does not come to rest")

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
        self.page.evaluate("() => taking.pass(700)")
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
        """For what the browser does beside the page's own clock, such as drawing a picture."""
        self.page.wait_for_timeout(1000 * seconds)

    def do_offline(self) -> None:
        self.page.evaluate("() => { taking.offline(); return taking.pass(5000); }")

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


def recipes(wanted: list[str]) -> tuple[dict[str, dict], set[str]]:
    """{part: recipe} with only the asked screens in it, each after the one it is like, and the parts of which only some were asked."""
    parts = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(RECIPES.glob("*.json")) if path.stem != "world"}
    unknown = set(wanted) - parts.keys() - {f"{part}/{name}" for part, recipe in parts.items() for name in recipe["screens"]}
    if unknown:
        raise SystemExit(f"no such part or screen: {', '.join(sorted(unknown))}")
    found = {}
    for part, recipe in parts.items():
        screens = {name: (recipe["screens"].get(screen.get("like"), {}), screen) for name, screen in recipe["screens"].items()
                   if not wanted or part in wanted or f"{part}/{name}" in wanted}
        if screens:
            found[part] = {**recipe, "screens": screens}
    return found, {part for part, recipe in found.items() if recipe["screens"].keys() != parts[part]["screens"].keys()}


def take(server: Server, context, options, world: dict, part: str, recipe: dict, device: str, lang: str) -> tuple[dict, list[str]]:
    """The asked screens of a part on one device in one language, {name: screen}, and what went wrong."""
    taken, wrong = {}, []
    names = versions()
    for name, screens in recipe["screens"].items():
        layers = [said(layer, lang, names) for layer in (world, recipe, *screens)]
        screen = {key: value for layer in layers for key, value in layer.items()}
        if device not in screen.get("devices", DEVICES):
            continue
        label, install, page, step = f"{part}/{name} {device} {lang}", Install(*layers), None, "opening"
        server.install = install
        try:
            page = Page(context, install, device, screen)
            for step in screen.get("do", []):
                page.do(step)
            step = "taking the picture"
            taken[name] = page.freeze()
            if options.look:
                page.page.screenshot(path=options.look / f"{part}-{name}-{device}-{lang}.png")
            wrong += [f"{label}: page error: {fault}" for fault in page.faults[:2]]
        except Exception as error:  # a mistake in one recipe does not cost the others
            wrong.append(f"{label}, {json.dumps(step, ensure_ascii=False)}: {str(error).split('Call log')[0].strip()[:200]}")
        finally:
            for open_page in context.pages:
                open_page.close()
        wrong += [f"{label}: no answer for {what}" for what in sorted(install.unanswered)]
    return taken, wrong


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
            done.append((part, device, lang, *take(server, contexts[device], options, world, part, recipe, device, lang)))
            print(f"  {part} {device} {lang}", flush=True)
        browser.close()
    server.shutdown()


def build(taken: dict) -> dict:
    """The file of a part on one device from its screens in both languages, {language: {name: screen}}."""
    rules: dict = {}  # of each window size, by their place in the product's own style sheets
    for screen in [screen for named in taken.values() for screen in named.values()]:
        screen["cls"] = f"{screen['w']}x{screen['h']}"
        rules.setdefault(screen["cls"], {}).update({(rule["at"], rule["text"]): rule for rule in screen.pop("rules")})
    same = {name for name, screen in taken["en"].items() if screen == taken["ru"][name]}  # nothing on them is translated
    return {"css": {size: sheet(found) for size, found in rules.items()},
            "scenes": {"any": {name: taken["en"][name] for name in sorted(same)},
                       **{lang: {name: named[name] for name in sorted(named.keys() - same)} for lang, named in taken.items()}}}


def changes(old: dict, new: dict) -> list[str]:
    """The screens whose markup differs, and "styles" if the rules do."""
    was, now = ({(lang, name): screen for lang in ("en", "ru") for name, screen in
                 {**file["scenes"].get("any", {}), **file["scenes"].get(lang, {})}.items()} for file in (old, new))
    return sorted({key[1] for key in was.keys() | now.keys() if was.get(key) != now.get(key)}) + ["styles"] * (old["css"] != new["css"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wanted", nargs="*", metavar="PART[/SCREEN]")
    parser.add_argument("--look", type=Path)
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    options = parser.parse_args()
    if options.look:
        options.look.mkdir(parents=True, exist_ok=True)
    world = json.loads((RECIPES / "world.json").read_text(encoding="utf-8"))
    chosen, tried = recipes(options.wanted)
    jobs = [(part, recipe, device, lang) for part, recipe in chosen.items() for device in DEVICES for lang in ("en", "ru")]
    done: list = []
    with ThreadPoolExecutor(options.jobs) as pool:
        for worker in [pool.submit(work, jobs, done, options, world) for _ in range(min(options.jobs, len(jobs)))]:
            worker.result()
    wrong = {part: sorted(line for its, _, _, _, lines in done for line in lines if its == part) for part in chosen}
    files, rules, as_read = store.read()
    for part, device in sorted({(part, device) for part, device, _, taken, _ in done if taken and not wrong[part]}):
        if part in tried:
            print(f"{part}-{device}: tried only, a part is written whole")
            continue
        name, new = f"{part}-{device}", build({lang: taken for its, on, lang, taken, _ in done if (its, on) == (part, device)})
        print(f"{name}: changed: {', '.join(changes(files.get(name, {'css': {}, 'scenes': {}}), new)) or 'none'}")
        files[name] = new
    if not options.dry:
        print("files written:", ", ".join(store.write(files, rules, as_read)) or "none")
    if any(wrong.values()):
        print("\nWRONG, and these parts keep their old pictures:", *[line for lines in wrong.values() for line in lines], sep="\n")
        return 1
    print("nothing went wrong")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
