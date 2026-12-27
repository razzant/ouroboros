"""A museum whose widget opens one exhibit: the one a card in a message names, or the whole collection.

The collection is a constant to keep the example small; your skill reads its own store here.
"""

import html
import secrets
from urllib.parse import urlencode

from starlette.responses import HTMLResponse, JSONResponse

COLLECTION = {
    7: {"name": "Brass astrolabe", "version": 3, "text": "Finds the hour from the height of a star."},
    9: {"name": "Tide clock", "version": 1, "text": "Its one hand goes round in a lunar day."},
    12: {"name": "Sealed letter", "version": 2, "text": "Nobody has opened it.", "on_view": False},
}


def on_view():
    return [{"exhibit": number, "name": item["name"], "version": item["version"]}
            for number, item in COLLECTION.items() if item.get("on_view", True)]


def read(query):
    """The one read behind every surface. It checks rights and version each time, and changes nothing."""
    try:
        number = int(query["exhibit"])
        expected = int(query["version"]) if "version" in query else None
    except (KeyError, ValueError):
        return 400, {"error": "Nothing to open: the exhibit's number or version is not a whole number."}
    item = COLLECTION.get(number)
    if item is None:
        return 404, {"error": f"Exhibit {number} is not in the collection: it was removed, or the number is wrong."}
    if not item.get("on_view", True):
        return 403, {"error": f"Exhibit {number} is in the closed store: you have no access to it."}
    if expected not in (None, item["version"]):
        return 409, {"changed": number, "error": f"Exhibit {number} has changed since this message: "
                                                 f"it was version {expected}, now it is version {item['version']}."}
    return 200, {"exhibit": number, "name": item["name"], "version": item["version"], "text": item["text"]}


def exhibits(request):
    return JSONResponse({"exhibits": on_view()}, headers={"Cache-Control": "no-store"})


def exhibit(request):
    status, answer = read(request.query_params)
    return JSONResponse(answer, status_code=status, headers={"Cache-Control": "no-store"})


# The page's own address outranks the card: only a page opened without one asks what the card names. The model wrote
# those numbers, so they are checked as they came: in an address the list [7] reads as "7", which `read` would take.
OPEN_THE_CARD = """
const input = (await window.OuroborosWidget?.input) ?? null;
const { exhibit, version } = input ?? {};
const wanted = exhibit === undefined ? { list: 1 } : version === undefined ? { exhibit } : { exhibit, version };
if (Object.values(wanted).every(Number.isSafeInteger)) location.replace(`page?${new URLSearchParams(wanted)}`);
else document.querySelector('p').textContent = "Nothing to open: the exhibit's number or version is not a whole number.";
"""


def page(request):
    query, nonce, status, script = request.query_params, secrets.token_urlsafe(18), 200, ""
    if "exhibit" in query:
        status, answer = read(query)
        if status == 200:
            body = f"<h2>{html.escape(answer['name'])}, version {answer['version']}</h2><p>{html.escape(answer['text'])}</p>"
        else:
            body = f"<p>{html.escape(answer['error'])}</p>"
        if "changed" in answer:
            body += f'<p><a href="page?{urlencode({"exhibit": answer["changed"]})}">Show it as it is now</a></p>'
    elif "list" in query:
        body = "<h2>All exhibits</h2>"
    else:
        body, script = "<p>Opening…</p>", OPEN_THE_CARD
    links = [(item["name"], {"exhibit": item["exhibit"]}) for item in on_view()] + [("All exhibits", {"list": 1})]
    links = "".join(f'<li><a href="page?{urlencode(to)}">{html.escape(name)}</a></li>' for name, to in links)
    return HTMLResponse(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Museum</title>
<style nonce="{nonce}">body {{ font: 15px/1.4 system-ui, sans-serif; margin: 16px; }} a {{ color: inherit; }}</style>
<script nonce="{nonce}" src="/api/widget-bridge.js"></script></head><body>{body}<nav><ul>{links}</ul></nav>
<script nonce="{nonce}" type="module">
window.OuroborosWidget?.onTheme((theme) => {{ document.documentElement.style.colorScheme = theme; }});
{script}</script></body></html>""", status_code=status, headers={
        "Cache-Control": "no-store",
        "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; base-uri 'none'",
    })


def list_exhibits(ctx):
    return {"exhibits": on_view()}


def register(api):
    api.register_tool("list_exhibits", list_exhibits, schema={"type": "object", "properties": {}},
                      description="List the museum's exhibits on view: number, name and version.")
    api.register_route("exhibits", exhibits, methods=("GET",))
    api.register_route("exhibit", exhibit, methods=("GET",))
    api.register_route("page", page, methods=("GET",))
    api.register_ui_tab("classic", "Museum", render={"kind": "module", "entry": "widget.js"})
    api.register_ui_tab("native", "Museum, native module", render={
        "kind": "module", "entry": "widget.mjs", "entry_type": "module",
    })
    api.register_ui_tab("page", "Museum, own page", render={"kind": "iframe", "route": "page", "height": 320})
