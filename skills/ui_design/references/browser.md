# Render, look, measure

Look before you measure. A screenshot is a picture you must actually open; a measurement is evidence, never a verdict.
`W×H` below is the viewer's window from the brief or the owner-client facts, not a constant.

## Ouroboros, with its own tools

- `browse_page(url, output="screenshot", viewport="WxH", engine="webkit")` renders the page and attaches the pixels to your context in the same round. `file://` paths work. Name the engine you used: WebKit approximates the macOS layout and may download on first use; Chromium is bundled.
- `browser_action(action="screenshot")` keeps the capture in the browser session but does not show it to you; follow it with `analyze_screenshot`, or take the picture with `browse_page` instead.
- `browser_action(action="evaluate", value=<the text of measure.js>)` calls the snippet on the current page and returns its facts and findings. Take the screenshot first so the page has painted; WebKit can report one width before the first paint and another after. A long result comes back as a bounded view with its whole text kept as an exact source; to keep a frozen page as a frame, freeze it with the script below and write the frame to a file.
- Detail: judge it on a crop at device scale 2 from the script below, never on a stitched or scaled sheet.
- Optional, never a check of tests, CI, a release or a schedule (its own tests run in the UI browser lane): `references/live_stand.py` (Python with Playwright; its docstring is the manual) captures every place and view of Ouroboros's own interface on the live data, read-only, with every write answered locally, and diffs the stylesheets of two `web/` folders on one page; `references/place_plan.py` beside it reads which places a change of `web/` touches.

## A script, for Ouroboros or a delegated session

- Before launch, prevent speaker output unless the owner explicitly asks to hear it. Headless browsers can play sound. Leave system volume and other browsers alone.
- Use both Chromium flags. Install `browser_quiet.js` on each context before its first page to block speech. In WebKit it also mutes media and sets Web Audio speaker gain to zero so processing can continue. Controls and autoplay can change. The script cannot mute the device. Native controls can briefly unmute before the page gets the event. Closed declarative shadow roots and detached clones can hide players. Use silent files for player tests, Chromium for unknown pages, and an isolated audio sink for WebKit with real sound. Inspect audio from files.
- Open the delivered file the way the owner will: copy the lone file into an empty folder and open it from there, so anything it still fetches shows up as a failed request.
- Viewport and engine come from the brief (the viewer's window, device scale factor 2, their engine). Use the existing browser cache named by `PLAYWRIGHT_BROWSERS_PATH` or the host facts. For the Python example, if WebKit is bundled beside the Linux app’s Playwright SDK, set `PLAYWRIGHT_BROWSERS_PATH=0` for that command. Leave an explicit operator path alone. Make one bounded check for a Python or Node that imports Playwright; no disk hunting.
- Screenshot, then read the PNG yourself with your native image tool. Then evaluate the measurement snippet. Then crops of the compared element.
- A readonly session that cannot run a browser says so and returns the file for the parent to look at. Never write "I looked" about a picture you did not see.

These examples open `page.html` with a `.card` element from the checkout root. For a standalone skill, point `refs` at its `references` folder.

### Python

```python
import json, pathlib, shutil, tempfile
from playwright.sync_api import sync_playwright

W, H = 1280, 800                                                            # the viewer's window
src = pathlib.Path("page.html").resolve()
refs = pathlib.Path("skills/ui_design/references")
quiet = (refs / "browser_quiet.js").read_text(encoding="utf-8").strip()
if not quiet:
    raise RuntimeError("Empty browser_quiet.js")
call = lambda name, opts: f"({(refs / name).read_text()})({json.dumps(opts)})"
with tempfile.TemporaryDirectory() as folder, sync_playwright() as pw:
    tmp = pathlib.Path(folder); shutil.copy(src, tmp / src.name)           # opened alone, as delivered
    engine = pw.chromium                                                   # or pw.webkit on a silent input
    args = ["--disable-audio-output", "--mute-audio"] if engine.name == "chromium" else None
    with engine.launch(args=args) as browser:
        context = browser.new_context(viewport={"width": W, "height": H},
                                      device_scale_factor=2, color_scheme="light")
        context.add_init_script(f"{quiet}({json.dumps(engine.name)})")
        page = context.new_page()
        failed = []; page.on("requestfailed", lambda r: failed.append(r.url))
        page.goto((tmp / src.name).as_uri(), wait_until="load"); page.wait_for_timeout(500)
        page.screenshot(path="first-screen.png")                                # look at this file yourself
        report = page.evaluate(call("measure.js", {"subject": ".card"}))
        page.locator(".card").screenshot(path="subject@2x.png")
        # To freeze a live page as a comparison frame instead, open its URL and run:
        #   frozen = page.evaluate(call("freeze.js", {}))
        #   pathlib.Path("frame.html").write_text(frozen["html"])
        #   frozen["missing"] names what the frame lacks or could not confirm: fix it or say so, and look at the frame beside the live page.
        print(json.dumps(report, ensure_ascii=False, indent=1), failed)
```

### Node

```js
const engine = require("playwright").chromium;                             // or webkit on a silent input
const fs = require("fs"), os = require("os"), path = require("path"), { pathToFileURL } = require("url");
const [W, H] = [1280, 800];                                                 // the viewer's window
const refs = path.resolve("skills/ui_design/references");
const quiet = fs.readFileSync(path.join(refs, "browser_quiet.js"), "utf8").trim();
if (!quiet) throw new Error("Empty browser_quiet.js");
const call = (name, opts) => `(${fs.readFileSync(path.join(refs, name), "utf8")})(${JSON.stringify(opts)})`;
const src = path.resolve("page.html"), tmp = fs.mkdtempSync(path.join(os.tmpdir(), "look-"));
(async () => {
  let browser;
  try {
    fs.copyFileSync(src, path.join(tmp, path.basename(src)));                // opened alone, as delivered
    const args = engine.name() === "chromium" ? ["--disable-audio-output", "--mute-audio"] : [];
    browser = await engine.launch({ args });
    const context = await browser.newContext({ viewport: { width: W, height: H },
                                               deviceScaleFactor: 2, colorScheme: "light" });
    await context.addInitScript({ content: `${quiet}(${JSON.stringify(engine.name())})` });
    const page = await context.newPage();
    const failed = []; page.on("requestfailed", r => failed.push(r.url()));
    await page.goto(pathToFileURL(path.join(tmp, path.basename(src))).href, { waitUntil: "load" });
    await page.waitForTimeout(500);
    await page.screenshot({ path: "first-screen.png" });                       // look at this file yourself
    const report = await page.evaluate(call("measure.js", { subject: ".card" }));
    await page.locator(".card").screenshot({ path: "subject@2x.png" });
    console.log(JSON.stringify(report, null, 1), failed);
  } finally {
    try { await browser?.close(); }
    finally { fs.rmSync(tmp, { recursive: true, force: true }); }
  }
})();
```

## What to do with the result

Read the first screen as a stranger: what is the primary thing, what does each box look like it is, is anything clipped, covered or stuck. Then read the findings and keep the ones the viewer would notice. Fix, look again, and stop when the frame is right. Report the engine, the viewport, what you looked at and what you measured, in that order.
