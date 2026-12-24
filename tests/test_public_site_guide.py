"""The user guide of the public site (site/guide, site/src/guide, site/public/guide): both languages name the same controls,
every step has its picture, and docs/ holds these very texts and pictures. That docs/ is the build of the code as well is
proven by CI, which builds the site again on tags and on request ("Verify generated Pages output")."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SITE, DOCS = REPO / "site", REPO / "docs"
TEXTS, PUBLIC = SITE / "guide" / "text", SITE / "public" / "guide"
NOT_TEXT = {"id", "ids", "rel", "to", "min", "example", "extra", "version"}


def _guide():
    files = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in TEXTS.glob("*.json")}
    return files, {name: files[name] for name in files.keys() - {"page", "terms", "say"}}


def _texts(value, where):
    """Every text of a file with its place; a text is a [Russian, English] pair."""
    if isinstance(value, dict):
        for key in value.keys() - NOT_TEXT:
            yield from _texts(value[key], f"{where}.{key}")
    elif isinstance(value, str):
        yield where, [value]
    elif value and all(isinstance(item, str) for item in value):
        yield where, value
    else:
        for i, item in enumerate(value):
            yield from _texts(item, f"{where}[{i}]")


def _said(value, number=None):
    """The words of a text in reading order: of one language of a source, or of a published page."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [word for key in value if key not in NOT_TEXT for word in _said(value[key], number)]
    if isinstance(value, list):
        pair = number is not None and len(value) == 2 and all(isinstance(item, str) for item in value)
        return [value[number]] if pair else [word for item in value for word in _said(item, number)]
    return []


def test_both_languages_name_the_same_controls_and_link_to_the_same_lessons():
    files, lessons = _guide()
    order = [lesson for section in files["page"]["sections"] for lesson in section["ids"]]
    assert sorted(order) == sorted(lessons) and all(lessons[name]["id"] == name for name in order)
    assert {lesson for name in order for lesson in lessons[name]["rel"]} <= set(order)
    assert {term["to"] for term in files["terms"] if "to" in term} <= set(order)
    for name, content in files.items():
        for where, pair in _texts(content, name):
            corner = where.endswith("table.head[0]")  # the corner of a table may be empty
            assert len(pair) == 2 and (corner or all(text.strip() for text in pair)), (where, "needs both languages", pair)
            links, controls = ([set(re.findall(mark, text)) for text in pair] for mark in (r"\[\[([\w-]+)\|", r"`([^`]+)`"))
            assert links[0] == links[1] and links[0] <= set(order), (where, links)
            assert controls[0] == controls[1], (where, controls[0] ^ controls[1])


def test_every_step_has_a_picture_and_every_picture_is_published():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed; the list of pictures is a JavaScript module")
    script = 'import { VISUALS } from "./site/src/guide/visuals.js"; console.log(JSON.stringify(VISUALS))'
    listing = subprocess.run([node, "--input-type=module", "-e", script], cwd=REPO, capture_output=True, text=True, encoding="utf-8", timeout=30, check=True)
    visuals, (files, lessons) = json.loads(listing.stdout), _guide()
    index = json.loads((SITE / "src" / "guide" / "scenes.index.json").read_text(encoding="utf-8"))
    assert visuals.keys() == lessons.keys()
    screens = {f"{file.split('-')[0]}/{name}" for file, sets in index.items() for key, names in sets.items() if key != "v" for name in names}
    shown = set(re.findall(r'"([a-z]+/[\w-]+)"', listing.stdout))
    assert shown == screens, ("not published", shown - screens, "not shown", screens - shown)
    for name, lesson in lessons.items():
        assert len(visuals[name]["v"]) == len(lesson["steps"]), name
        for view, step in zip(visuals[name]["v"], lesson["steps"]):
            assert any(view.get(kind) for kind in ("scene", "piece", "talk", "terminal", "tree")), (name, step["t"])
            assert not view.get("pins") or len(view["pins"]) == len(step["list"]), (name, step["t"])  # a mark for every line
    typed = {action[1] for lesson in visuals.values() for view in lesson["v"] for action in view.get("do", []) if action[0] == "type"}
    assert typed == files["say"].keys()
    for file, entry in index.items():
        content = (PUBLIC / "scenes" / f"{file}.json").read_bytes()
        assert hashlib.sha256(content).hexdigest()[:8] == entry["v"], file
        if file != "styles":
            held = {key: sorted(names) for key, names in json.loads(content)["scenes"].items()}
            assert held == {key: names for key, names in entry.items() if key != "v"}, file
    assert {path.stem for path in (PUBLIC / "scenes").glob("*.json")} == index.keys()


def _tool(name: str):
    """A part of site/scripts/screens that needs no browser."""
    spec = importlib.util.spec_from_file_location(f"guide_screens_{name}", SITE / "scripts" / "screens" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_screen_has_a_whole_recipe():
    """What site/scripts/screens/take.py would trip over without a browser: a published picture (each device, both languages) without
    a recipe or the other way round, a key or a step it does not know, words in one language, a missing row or file."""
    index = json.loads((SITE / "src" / "guide" / "scenes.index.json").read_text(encoding="utf-8"))
    published = {lang: {(file, name) for file, sets in index.items() for name in [*sets.get("any", []), *sets.get(lang, [])]} for lang in ("en", "ru")}
    tool, folder = _tool("recipes"), SITE / "guide" / "screens"
    known = tool.read(folder)
    recipes = {(f"{part}-{device}", name) for part, screens in known.items() for name, recipe in screens.items() for device in recipe["devices"]}
    assert published["en"] == published["ru"] == recipes | {(f"{tool.BY_HAND}-desk", name) for name in ("idle", "owner", "speak", "notes")}

    def walk(value, where):
        if isinstance(value, dict):
            assert len(value.keys() & {"ru", "en"}) != 1, (where, "needs both languages")
            if value.keys() in ({"file"}, {"file", "name"}):
                files = value["file"].values() if isinstance(value["file"], dict) else [value["file"]]
                assert all((folder / name).is_file() for name in files), (where, "names a file that is not there")
            for words in (value[key] for key in ("you", "ouroboros") if key in value):
                assert isinstance(words, dict) or not words, (where, "is said in one language")
        for key, item in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
            walk(item, f"{where}.{key}")

    for path in folder.glob("*.json"):
        walk(json.loads(path.read_text(encoding="utf-8")), path.stem)
    code = ast.parse((SITE / "scripts" / "screens" / "take.py").read_text(encoding="utf-8"))
    steps = {node.name: node.args for node in ast.walk(code) if isinstance(node, ast.FunctionDef) and node.name.startswith("do_")}
    for part, name, recipe in ((part, name, recipe) for part, screens in known.items() for name, recipe in screens.items()):
        assert recipe.keys() <= tool.KEYS, (part, name, "has a key the tool does not know")
        for step in recipe["do"]:
            asks = steps.get(f"do_{step[0]}")
            assert asks and (asks.vararg or len(asks.args) == len(step)), (part, name, step, "is no step of the tool, or has a word too few or too many")
            assert step[0] != "attach" or len(step) > 1 and all("name" in file and file.keys() & {"file", "size"} for file in step[1:]), (part, name, step)
        for row in (row for rows in recipe.get("rooms", {}).values() for row in rows):
            said = recipe["talk"].get(row, {}) if isinstance(row, str) else row
            assert "at" in said and said.keys() & {"you", "ouroboros"}, (part, name, row, "is no row of a chat")


class _Texts(HTMLParser):
    """The exact words of every element, as stage.js reads them."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.open: list[list[str]] = [[]]
        self.seen: set[str] = set()
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag not in ("br", "hr", "img", "input", "wbr"):
            self.open.append([])

    def handle_data(self, data):
        self.open[-1].append(data)

    def handle_endtag(self, tag):
        words = "".join(self.open.pop())
        self.seen.add(words.strip())
        self.open[-1].append(words)


def test_what_a_step_points_at_by_its_words_is_on_a_picture():
    """visuals.js points at `text:Its words`: after the screens are taken again a renamed control is noticed here.
    Whether it stands on the very picture of that step only a browser tells."""
    files = _tool("store").read()[0]
    code = re.sub(r"^\s*(//|/?\*).*$", "", (SITE / "src" / "guide" / "visuals.js").read_text(encoding="utf-8"), flags=re.M)
    words = set(re.findall(r'"text:([^"^#]+)', code)) | set(re.findall(r'\bbox\("([^"]+)"', code))
    assert len(words) > 30
    for screen in (screen for lang in ("any", "en", "ru") for file in files.values() for screen in file["scenes"].get(lang, {}).values()):
        if words:
            words -= _Texts(screen["body"]).seen
    assert not words


def test_docs_hold_the_built_guide():
    sources = {path.relative_to(PUBLIC) for path in PUBLIC.rglob("*") if path.is_file()}
    built = {path.relative_to(DOCS / "guide") for path in (DOCS / "guide").rglob("*") if path.is_file()}
    assert built == sources | {Path("index.html"), Path("ru/index.html")}
    for path in sources:
        assert (PUBLIC / path).read_bytes() == (DOCS / "guide" / path).read_bytes(), path
    files, lessons = _guide()
    bundles = set()
    for number, page, lang, address in ((1, "index.html", "en", "/guide/"), (0, "ru/index.html", "ru", "/guide/ru/")):
        html = (DOCS / "guide" / page).read_text(encoding="utf-8")
        assert f'<link rel="canonical" href="https://ouroboros-agent.ai{address}">' in html, page
        bundles |= set(re.findall(r'"/assets/(guide-[^"]+)"', html))
        data = json.loads(re.search(r'id="guide-data">(.*?)</script>', html, re.S)[1])
        for source, built in ((files["page"]["lead"], "lead"), (files["page"]["sections"], "sections"), (files["terms"], "terms"), (files["say"], "say")):
            assert _said(source, number) == _said(data[built]), (page, built)
        assert data["version"] == files["page"]["version"] and 'href="/guide/?en"' in html, page  # "?en": the EN button holds
        published = {topic["id"]: topic for topic in data["topics"]}
        for name, lesson in lessons.items():
            for text in lesson.keys() - NOT_TEXT - {"keys"}:  # built from the sources as they are now
                assert _said(lesson[text], number) == _said(published[name][text]), (page, name, text)
            assert f'<a class="hit" href="#/{name}" data-open="{name}"' in html, (page, name, "no card opens it")
            # and readable without JavaScript, by a search engine too
            article = html.split(f'<article id="/{name}">', 1)[1].split("</article>", 1)[0]
            plain = re.sub(r"\W+", "", unescape(re.sub(r"<[^>]+>", "", article)))
            for step in lesson["steps"]:
                for text in (step["t"][number], step["p"][number]):
                    assert re.sub(r"\W+", "", re.sub(r"\[\[[\w-]+\|", "", text)) in plain, (page, name, text)
        assert "<!-- " not in html, page
        assert set(re.findall(r'hreflang="([\w-]+)" href="([^"]+)"', html)) >= {
            ("en", "https://ouroboros-agent.ai/guide/"), ("ru", "https://ouroboros-agent.ai/guide/ru/"), ("x-default", "https://ouroboros-agent.ai/guide/")}
        for asset in re.findall(r'(?:src|href)="(/(?:assets|fonts|guide)/[^"#?]+\.\w+)"', html):
            assert (DOCS / asset[1:]).is_file(), (page, asset)
        stamp = hashlib.sha256((PUBLIC / f"og-{lang}.png").read_bytes()).hexdigest()[:10]
        assert re.findall(r'content="https://ouroboros-agent\.ai/guide/(og-[^"]+)"', html) == [f"og-{lang}.png?v={stamp}"] * 2, page
    assert {path.name for path in (DOCS / "assets").glob("guide-*")} == bundles
