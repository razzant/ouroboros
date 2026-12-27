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


def _letters(text):
    """The letters and digits of a text, of a source or of a page: its marks, punctuation and typography aside."""
    return re.sub(r"\W+", "", re.sub(r"\[\[[\w-]+\|", "", text))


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
    pages = {Path("index.html"), Path("ru/index.html")}
    pages |= {Path(lang, name, "index.html") for lang in ("", "ru") for name in _guide()[1]}
    assert built == sources | pages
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
            assert f'<a class="hit" href="{address}{name}/" data-open="{name}"' in html, (page, name, "no card opens it")
            # and readable without JavaScript, by a search engine too; "#/name" still finds it there
            article = html.split(f'<article id="/{name}">', 1)[1].split("</article>", 1)[0]
            plain = re.sub(r"\W+", "", unescape(re.sub(r"<[^>]+>", "", article)))
            for step in lesson["steps"]:
                for text in (step["t"][number], step["p"][number]):
                    assert re.sub(r"\W+", "", re.sub(r"\[\[[\w-]+\|", "", text)) in plain, (page, name, text)
        assert "<!-- " not in html, page
        # only the English main page sends a reader of Russian on, and it keeps the old "#/name" address with them
        assert ('location.replace("/guide/ru/" + location.search + location.hash)' in html) == (lang == "en"), page
        assert set(re.findall(r'hreflang="([\w-]+)" href="([^"]+)"', html)) >= {
            ("en", "https://ouroboros-agent.ai/guide/"), ("ru", "https://ouroboros-agent.ai/guide/ru/"), ("x-default", "https://ouroboros-agent.ai/guide/")}
        for asset in re.findall(r'(?:src|href)="(/(?:assets|fonts|guide)/[^"#?]+\.\w+)"', html):
            assert (DOCS / asset[1:]).is_file(), (page, asset)
        stamp = hashlib.sha256((PUBLIC / f"og-{lang}.png").read_bytes()).hexdigest()[:10]
        assert re.findall(r'content="https://ouroboros-agent\.ai/guide/(og-[^"]+)"', html) == [f"og-{lang}.png?v={stamp}"] * 2, page
    assert {path.name for path in (DOCS / "assets").glob("guide-*")} == bundles


def test_every_lesson_is_a_page_of_its_own():
    """/guide/<lesson>/ and /guide/ru/<lesson>/: a title, a description and a canonical address of its own, the two
    languages naming each other, and the lesson readable without JavaScript, with links to the lessons around it."""
    files, lessons = _guide()
    origin, titles, descriptions = "https://ouroboros-agent.ai", [], []
    for number, lang in ((1, ""), (0, "ru/")):
        guide = (DOCS / "guide" / lang / "index.html").read_text(encoding="utf-8")
        loaded = re.findall(r'"/assets/(guide-[^"]+)"', guide)
        for name, lesson in lessons.items():
            html = (DOCS / "guide" / lang / name / "index.html").read_text(encoding="utf-8")
            address = f"/guide/{lang}{name}/"
            assert f'<link rel="canonical" href="{origin}{address}">' in html, address
            assert dict(re.findall(r'hreflang="([\w-]+)" href="([^"]+)"', html)) == {
                "en": f"{origin}/guide/{name}/", "ru": f"{origin}/guide/ru/{name}/", "x-default": f"{origin}/guide/{name}/"}, address
            titles.append(re.search(r"<title>([^<]+)</title>", html)[1])
            descriptions.append(re.search(r'name="description" content="([^"]+)"', html)[1])
            # it loads what the guide's page loads, and reads the words there
            assert re.findall(r'"/assets/(guide-[^"]+)"', html) == loaded and 'id="guide-data"' not in html, address
            # a lesson's address opens the language it names, whoever reads it; the other language is one link away
            assert not re.search(r'location\.(replace|assign)\b|location(\.href)?\s*=(?!=)|http-equiv="refresh"', html), address
            for tongue, other in (("en", ""), ("ru", "ru/")):
                assert f'<a href="/guide/{other}{name}/" lang="{tongue}"' in html, address
            article = html.split("<article ", 1)[1].split("</article>", 1)[0]
            assert article.startswith('class="lesson still"'), address
            assert f'<a href="/guide/{lang}{"" if lang else "?en"}">' in article, address  # the way up holds the language
            shown = _letters(unescape(re.sub(r"<[^>]+>", "", article.split(">", 1)[1])))  # not the tag's own label
            # every text of the lesson's file: definition, requirements, table, steps, notes and fixes among them
            for key in lesson.keys() - NOT_TEXT - {"keys", "sub"}:  # neither stands on the lesson's own page
                for text in _said(lesson[key], number):
                    assert _letters(text) in shown, (address, key, text)
            # and, in the same order, all that the guide's main page says of it in plain text: what a step types and draws
            # included, even where a paragraph above names the same words
            entry, at = guide.split(f'<article id="/{name}">', 1)[1].split("</article>", 1)[0], 0
            for piece in re.split(r"<[^>]+>", re.sub(r" \((?:optional|дополнительно)\)", "", entry)):
                words = _letters(unescape(piece))
                at = shown.find(words, at)
                assert at >= 0, (address, "missing or out of place", piece)
                at += len(words)
            if "table" in lesson:  # on a phone a cell names its column from an attribute
                assert {unescape(column) for column in re.findall(r'data-h="([^"]+)"', article)} == {
                    re.sub(r"`|\]\]|\[\[[\w-]+\|", "", head[number]) for head in lesson["table"]["head"][1:]}, address
            for related in lesson["rel"]:
                assert f'href="/guide/{lang}{related}/"' in article, (address, related)
                assert _letters(lessons[related]["name"][number] + lessons[related]["sub"][number]) in shown, (address, related)
            every = "".join(part["name"][number] + "".join(lessons[other]["name"][number] for other in part["ids"])
                            for part in files["page"]["sections"])
            assert _letters(every) in shown, (address, "the list of all lessons")
            assert "#/" not in html.split("<body>", 1)[1], address
            for asset in re.findall(r'(?:src|href)="(/(?:assets|fonts|guide)/[^"#?]+\.\w+)"', html):
                assert (DOCS / asset[1:]).is_file(), (address, asset)
    assert len(set(titles)) == len(titles) == len(set(descriptions)) == 2 * len(lessons)


def test_the_build_removes_only_the_pages_it_wrote_for_lessons_that_left(tmp_path):
    """prune-output.mjs after `vite build`, on a small docs/ of its own: a lesson that left takes its page and, in the
    same run, what only that page loaded; every other file in docs/guide stays where it is."""
    node = shutil.which("node")
    if not node:
        pytest.skip("needs Node")
    site, docs = tmp_path / "site", tmp_path / "docs"
    shutil.copytree(SITE / "src" / "guide", site / "src" / "guide")
    (site / "scripts").mkdir()
    shutil.copy(SITE / "scripts" / "prune-output.mjs", site / "scripts")

    def write(path, words):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(words, encoding="utf-8")

    write(site / "package.json", '{"type": "module"}')
    write(site / "guide" / "text" / "page.json", '{"sections": [{"ids": ["stays"]}]}')  # "consciousness" has left
    left = {lang: (DOCS / "guide" / lang / "consciousness" / "index.html").read_text(encoding="utf-8") for lang in ("", "ru/")}
    loaded = sorted({name for page in left.values() for name in re.findall(r'"/assets/(guide-[^"]+)"', page)})
    assert loaded
    for name in (*loaded, "guide-newbuild.js"):
        write(docs / "assets" / name, "")
    write(docs / "guide" / "index.html", '<script src="/assets/guide-newbuild.js"></script>')
    for lang, page in left.items():
        write(docs / "guide" / lang / "consciousness" / "index.html", page)
    unrelated = re.sub(r'"/assets/guide-[^"]+"', '""', left[""])
    kept = {
        "guide/consciousness/notes.txt": "beside the page that leaves",
        "guide/copy/index.html": unrelated,  # the page of one lesson under the name of another
        "guide/by-hand/index.html": "<title>not written by the build</title>",
        "guide/ru/drafts/words.txt": "a folder without a page",
        "guide/stays/index.html": "a lesson that is still in the guide",
    }
    for path, words in kept.items():
        write(docs / path, words)

    def prune():
        run = subprocess.run([node, str(site / "scripts" / "prune-output.mjs")], capture_output=True, text=True, encoding="utf-8")
        assert run.returncode == 0, run.stderr
        return run.stdout

    prune()
    after = {path.relative_to(docs).as_posix(): path.read_text(encoding="utf-8") for path in docs.rglob("*") if path.is_file()}
    assert {path: after.get(path) for path in kept} == kept
    assert set(after) == {*kept, "guide/index.html", "assets/guide-newbuild.js"}
    assert not (docs / "guide" / "ru" / "consciousness").exists()  # the page was all it held
    assert prune() == ""
