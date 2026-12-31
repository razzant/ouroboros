"""Mermaid diagrams are checked by the chat's own parser before an authored text is first shown, and a rejected one is
corrected by the model at most once (#4927, owner choice of 5 Dec 2026).

The carrier (the jsdom closure the server's check loads) is the locked set of packages it names; the shipped runner
reads diagrams as the chat does and judges them as Mermaid in a browser does (Chromium 158 gave the same verdicts for
the same kinds of diagrams with the same ``web/mermaid.min.js``; the two radar rows are this runner's alone, no browser
has judged radar yet); a repair rewrites only a rejected diagram's own lines; and the one model call per text is
claimed in the task's own rows before it is sent, so no replay, retry or Continue sends it again. Every diagram text
here is invented.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import tarfile
import types

import pytest

from ouroboros import mermaid_check, mermaid_repair, task_store
from ouroboros.task_results import load_task_result, write_task_result

REPO = pathlib.Path(__file__).resolve().parents[1]
ENV_DIR = REPO / "ouroboros" / "mermaid_env"


def _fence(body: str, lead: str = "", fence: str = "```", lang: str = "mermaid") -> str:
    rows = [f"{fence}{lang}", *body.split("\n"), fence]
    return "\n".join(f"{lead}{row}" if row or not lead else lead.rstrip() for row in rows)


# --- the carrier: what Git, the wheel, Docker and Update carry ------------------------------------------------------

def _archive():
    manifest = json.loads((ENV_DIR / "env.json").read_text(encoding="utf-8"))
    return manifest, (ENV_DIR / manifest["archive"]).read_bytes()


def test_the_archive_is_the_locked_closure_and_holds_only_safe_regular_files():
    from scripts.build_mermaid_env import tree_sha256

    manifest, body = _archive()
    lock_bytes = (ENV_DIR / "package-lock.json").read_bytes()
    lock = json.loads(lock_bytes)
    locked = {key[len("node_modules/"):]: entry for key, entry in lock["packages"].items() if key}
    assert hashlib.sha256(body).hexdigest() == manifest["sha256"] and len(body) == manifest["bytes"]
    assert hashlib.sha256(lock_bytes).hexdigest() == manifest["lockfile_sha256"]
    assert json.loads((ENV_DIR / "package.json").read_text())["dependencies"] == {
        "jsdom": locked["jsdom"]["version"]}
    assert {name: row["version"] for name, row in manifest["packages"].items()} == {
        name: entry["version"] for name, entry in locked.items()}
    files, versions, licenses, notices = {}, {}, {}, set()
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as bundle:
        for member in bundle:
            assert member.isreg() and mermaid_check._safe(member.name), member.name
            assert member.name.startswith("node_modules/") and member.mode in (0o644, 0o755), member.name
            data = bundle.extractfile(member).read()
            files[member.name] = (data, member.mode)
            folder, _, leaf = member.name[len("node_modules/"):].rpartition("/")
            if leaf == "package.json" and folder in locked:
                versions[folder], licenses[folder] = json.loads(data)["version"], json.loads(data)["license"]
            if folder in locked and leaf.upper().startswith(("LICENSE", "LICENCE")):
                notices.add(folder)
    assert versions == {name: entry["version"] for name, entry in locked.items()}  # each package is its locked one
    assert licenses == {name: row["license"] for name, row in manifest["packages"].items()}
    # Each package's own notice travels with it; saxes publishes none, so its upstream LICENSE ships beside the archive.
    assert set(locked) - notices == {"saxes"} and hashlib.sha256((ENV_DIR / "saxes-LICENSE").read_bytes()).hexdigest() \
        == "0fac2374380621b22e6b50451057721a9c52935b02d16d106a9f04897f061d0e"
    assert tree_sha256(files) == manifest["tree_sha256"] and len(files) == manifest["files"]
    assert all(not entry.get("hasInstallScript") and "/node_modules/" not in name for name, entry in locked.items())


def test_a_damaged_archive_unpacks_nothing_and_its_diagrams_stay_unknown(tmp_path, monkeypatch):
    shipped = tmp_path / "mermaid_env"
    shutil.copytree(ENV_DIR, shipped)
    archive = shipped / "jsdom-env.tar.gz"
    archive.write_bytes(archive.read_bytes()[:-1] + b"\0")
    monkeypatch.setattr(mermaid_check, "ENV_DIR", shipped)
    with pytest.raises(mermaid_check.MermaidUnavailable, match="does not match"):
        with mermaid_check.environment():
            pass
    monkeypatch.setattr(mermaid_check, "_node", lambda: "node")
    assert mermaid_check.check(_fence("flowchart LR\n  A --> B")) is None


def test_without_the_pins_node_the_check_is_unknown_and_nothing_is_downloaded(monkeypatch):
    from ouroboros import platform_layer, server_boot

    monkeypatch.setattr(platform_layer, "resolve_bundled_node", lambda: None)
    monkeypatch.setattr(server_boot, "request_pinned_node", lambda *a, **k: pytest.fail("a send never downloads Node"))
    monkeypatch.setattr(mermaid_check, "environment", lambda: pytest.fail("nothing is unpacked without Node"))
    assert mermaid_check.check(_fence("flowchart LR\n  A --> B")) is None


def test_prose_that_only_mentions_mermaid_starts_nothing(monkeypatch):
    monkeypatch.setattr(mermaid_check, "run", lambda *a, **k: pytest.fail("no fence names mermaid"))
    for text in ("Mermaid could draw this later.", "a `mermaid` span", "```mermaid-ish\n```", "```\nmermaid\n```"):
        assert mermaid_check.names_mermaid(text) is (text == "```mermaid-ish\n```")  # a cheap superset only
    assert mermaid_check.check("We could draw it in mermaid later.") == []
    for text in ("> - ```mermaid\n", "1.  ~~~ mermaid\n", "\t```mermaid x\n", "x\r```mermaid\r",
                 "``` mermaid\n", "```﻿mermaid\n"):  # marked trims info words as JavaScript does
        assert mermaid_check.names_mermaid(text), text


# --- the shipped runner, under a real Node ---------------------------------------------------------------------------

def _meets_jsdom_engines(version: str) -> bool:
    """Whether Node ``version`` (``24.22.3``) is in the shipped jsdom's own engines range (its lockfile row)."""
    lock = json.loads((mermaid_check.ENV_DIR / "package-lock.json").read_text(encoding="utf-8"))
    have = tuple(int(part) for part in version.lstrip("v").split(".")[:3])
    for alternative in lock["packages"]["node_modules/jsdom"]["engines"]["node"].split("||"):
        caret, *floor = re.fullmatch(r"\s*(\^|>=)(\d+)\.(\d+)\.(\d+)\s*", alternative).groups()
        floor = tuple(map(int, floor))
        if have >= floor and (caret == ">=" or have[0] == floor[0]):
            return True
    return False


@pytest.fixture(scope="module")
def runner():
    """The shipped runner under the Node a send runs, the pin's (``platform_layer.resolve_bundled_node``); without
    it, a PATH Node only inside the shipped jsdom's engines range (the pin's own lookup is tested in its module)."""
    from ouroboros import node_runtime
    from ouroboros.platform_layer import resolve_bundled_node

    node = resolve_bundled_node() or shutil.which("node")
    version = node_runtime.probe_node_version(node) if node else ""
    if not version or not _meets_jsdom_engines(version):
        pytest.skip(f"no pinned Node and no PATH Node in jsdom's engines range ({version or 'none'})")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mermaid_check, "_node", lambda: node)
        yield node


_LONG = "flowchart LR\n" + "\n".join(f"  N{i} --> N{i + 1}" for i in range(2600))
# (source, how the chat reads its fence, verdict): Chromium 158 rejects exactly the "error" kinds (radar: unjudged).
_DIAGRAMS = [
    ('flowchart LR\n  A[Склад] -->|"Поставка (север)"| B[Порт]', "plain", "ok"),
    ("flowchart LR\n  A[Склад] -->|Поставка (север)| B[Порт]", "plain", "error"),
    ("sequenceDiagram\n  participant A as Склад\n  A->>B: утро / 40%", "quote", "ok"),
    ("sequenceDiagram\n  alt Ветка\n  A->>B: утро", "list", "error"),
    ('radar-beta\n  title Сравнение вариантов\n  axis speed["Скорость"], price["Цена"], comfort["Удобство"]\n'
     '  curve a["Вариант А"]{4, 3, 5}\n  curve b["Вариант Б"]{3, 5, 2}\n  max 5\n  min 0', "plain", "ok"),
    ('radar-beta\n  axis speed["Скорость"], price["Цена"]\n  curve a["Вариант А"]{4, 3', "plain", "error"),
    ('flowchart LR\n  A["Мост &amp; река<br>вечер"] -->|Рейс &#40;юг&#41;| B', "info", "ok"),
    ('pie title Доли\n  "Город" : 60\n  "Село" : 40', "tilde", "ok"),
    ("gitGraph\n  commit\n  chekout dev", "plain", "error"),
    ("qwertyDiagram\n  A --> B", "plain", "error"),
    ('%%{init: {"theme":"dark"}}%%\nflowchart LR\n  A -->|плохо (x)| B', "plain", "error"),
    (_LONG, "plain", "too_long"),
]


def _written(source: str, how: str) -> str:
    return {"plain": _fence(source), "quote": "> Цитата:\n>\n" + _fence(source, "> "),
            "list": "- Пункт:\n\n" + _fence(source, "  "), "info": _fence(source, lang="mermaid wide"),
            "tilde": _fence(source, fence="~~~")}[how]


_NOT_DIAGRAMS = [_fence("flowchart LR\n  A -->|x (y)| B", lang="mermaid-x"),
                 _fence("flowchart LR\n  A -->|x (y)| B", lang="&#109;ermaid"),
                 "    ```mermaid\n    flowchart LR\n    ```"]  # indented code


def test_the_runner_reads_diagrams_as_the_chat_does_and_judges_them_as_the_browser_does(runner):
    text = "\n\n".join(["Вступление.", *(_written(source, how) for source, how, _ in _DIAGRAMS), *_NOT_DIAGRAMS,
                        "```mermaid\nflowchart LR\n  A -->|x (y)| B"])  # still being written: no closing fence
    rows = mermaid_check.check(text)
    assert [(row["source"], row["verdict"]) for row in rows] == [(source, verdict) for source, _, verdict in _DIAGRAMS]
    assert all(row["placed"] for row in rows) and [row["index"] for row in rows] == list(range(len(_DIAGRAMS)))
    assert all(row["message"] for row in rows if row["verdict"] == "error")  # Mermaid's own words for the repair


def test_a_repair_rewrites_only_the_lines_of_the_diagrams_it_corrects(runner):
    rejected = ">   A[Склад] -->|Поставка (север)| B[Порт]\r\n"
    text = ("Вступление с формулой $a+b$.\r\n\r\n> ```mermaid\r\n> flowchart LR\r\n" + rejected + "> ```\r\n\r\n"
            "- Пункт:\r\n\r\n  ```mermaid\r\n  flowchart LR\r\n    C -->|Рейс (юг)| D\r\n  ```\r\n\r\n"
            "```mermaid\r\nflowchart LR\r\n  E --> F\r\n```\r\n\r\n"
            "```mermaid\r\ngitGraph\r\n  commit\r\n  chekout dev\r\n```\r\nЗаключение.\r\n")
    assert [row["verdict"] for row in mermaid_check.check(text)] == ["error", "error", "ok", "error"]
    result = mermaid_check.repair(text, {
        0: 'flowchart LR\n  A[Склад] -->|"Поставка (север)"| B[Порт]',  # corrected
        1: "flowchart LR\n  C -->|Рейс (юг)| D",  # still rejected
        3: "gitGraph\n  commit\n```\n  checkout dev",  # would end its fence early
        7: "flowchart LR\n  X --> Y"})  # no such diagram
    assert result["applied"] == [0]
    assert result["rejected"] == {"1": "error", "3": "structure", "7": "unplaced"}
    assert result["text"] == text.replace(rejected, '>   A[Склад] -->|"Поставка (север)"| B[Порт]\r\n')


def test_the_runner_judges_what_the_page_draws_up_to_its_limit(runner):
    """Info words JavaScript trims open a diagram, Mermaid's own error picture is no drawing, and the size limit is
    counted on the same source the page counts (``richSourceTooLong``)."""
    within = "flowchart LR\n  A --> B\n%% ".ljust(32768, "x")
    rows = mermaid_check.check("\n\n".join([_fence("flowchart LR\n  A -->|Рейс (юг)| B", lang=" mermaid"),
                                            _fence("error"), _fence(within), _fence(within + "x")]))
    assert [row["verdict"] for row in rows] == ["error", "error", "ok", "too_long"]
    assert "'error'" in rows[1]["message"]


_ROWS = ["```mermaid", "flowchart LR", "  A -->|Шаг (А)| B", "```"]


@pytest.mark.parametrize("lead, rewritten", [
    ("\t", ["\t```mermaid", "\tflowchart LR", '\t  A -->|"Шаг (А)"| B', "\t```"]),  # a list item's tab stays a tab
    (">", [">```mermaid", "> flowchart LR", '>  A -->|"Шаг (А)"| B', ">```"]),  # a bare quote mark takes its space
])
def test_a_repair_keeps_its_containers_marks_and_the_rows_indentation(runner, lead, rewritten):
    head = "1. Обзор:\n\n" if lead == "\t" else "Цитата:\n\n"
    text = head + "\n".join(lead + row for row in _ROWS) + "\n\nКонец."
    (row,) = mermaid_check.check(text)
    assert (row["verdict"], row["placed"]) == ("error", True)
    fixed = row["source"].replace("|Шаг (А)|", '|"Шаг (А)"|')
    result = mermaid_check.repair(text, {0: fixed})
    assert (result["applied"], result["rejected"]) == ([0], {})
    assert result["text"] == head + "\n".join(rewritten) + "\n\nКонец."
    assert [(row["source"], row["verdict"]) for row in mermaid_check.check(result["text"])] == [(fixed, "ok")]


def test_a_replacement_stays_the_diagram_it_replaces_unless_its_type_was_unknown(runner):
    text = "Схема:\n\n" + _fence("flowchart LR\n  A -->|Рейс (юг)| B") + "\n\n" + _fence("flowchartt LR\n  C --> D")
    assert [row["verdict"] for row in mermaid_check.check(text)] == ["error", "error"]
    result = mermaid_check.repair(text, {0: 'pie title Доли\n  "Город" : 60', 1: "flowchart LR\n  C --> D"})
    assert (result["applied"], result["rejected"]) == ([1], {"0": "type"})  # a misspelled header has no type to keep
    assert result["text"] == text.replace("flowchartt LR", "flowchart LR")


def test_what_one_diagrams_parse_throws_is_its_error_and_its_siblings_are_still_judged(runner):
    """Only the page failing to parse a known diagram makes a check unknown; an edge style past the diagram's edges
    throws a TypeError of that diagram alone."""
    rows = mermaid_check.check("\n\n".join(_fence(source) for source in (
        "flowchart LR\n  A --> B\n  linkStyle 1 interpolate basis", "flowchart LR\n  A -->|Рейс (юг)| B",
        "flowchart LR\n  C --> D")))
    assert [row["verdict"] for row in rows] == ["error", "error", "ok"]
    assert "interpolate" in rows[0]["message"] and "Parse error" in rows[1]["message"]


def test_a_gantt_is_judged_with_the_dates_its_drawing_reads(runner):
    """A Gantt's dates are read only when it is drawn, so a replacement that mends the grammar around a date Mermaid
    cannot read is refused and the original stays."""
    text = _fence("gantt\n  typo\n  Task :task, next-monday, 1d")
    assert [row["verdict"] for row in mermaid_check.check(text)] == ["error"]
    refused = mermaid_check.repair(text, {0: "gantt\n  title Schedule\n  Task :task, next-monday, 1d"})
    assert (refused["text"], refused["applied"], refused["rejected"]) == (text, [], {"0": "error"})
    dated = "gantt\n  title Schedule\n  dateFormat YYYY-MM-DD\n  Task :task, 2026-12-07, 1d"
    assert (mermaid_check.repair(text, {0: dated})["text"], mermaid_check.check(_fence(dated))[0]["verdict"]) \
        == (_fence(dated), "ok")
    (row,) = mermaid_check.check(_fence(
        "---\ntitle: План\n---\ngantt\n  dateFormat YYYY-MM-DD\n  Task :t, next-monday, 1d"))  # its own header too
    assert (row["verdict"], row["message"]) == ("error", "Invalid date:next-monday")


_SPOILT = "flowchart LR\n  A -->|Рейс (юг)| B"
_MENDED = 'flowchart LR\n  A -->|"Рейс (юг)"| B'


def _placed(body: str) -> str:
    """A repeated link definition (read without a token of its own), then one diagram as written and three of
    ``body``: in a quote, in a tab-indented item of CRLF lines and at the top level like the first."""
    return ('[ref]: https://example.test/first\n\n[ref]: https://example.test/second\n  "Second section"\n\n'
            + _fence(_SPOILT) + "\n\n> Цитата:\n>\n" + _fence(body, "> ") + "\r\n\r\n- Пункт:\r\n\r\n"
            + _fence(body, "\t").replace("\n", "\r\n") + "\r\n\r\n" + _fence(body) + "\n")


def test_a_diagram_is_placed_where_marked_took_it_and_each_identical_one_is_its_own(runner):
    """The lines after what marked read without a token still place each diagram where marked took it, and a diagram
    identical to another is corrected in its own lines alone."""
    text = _placed(_SPOILT)
    assert [(row["placed"], row["source"]) for row in mermaid_check.check(text)] == [(True, _SPOILT)] * 4
    result = mermaid_check.repair(text, {1: _MENDED, 2: _MENDED, 3: _MENDED})
    assert (result["applied"], result["rejected"], result["text"]) == ([1, 2, 3], {}, _placed(_MENDED))


def _contained(body: str) -> str:
    """In a quote and in a tab-indented list item of CRLF lines, a repeated link definition (read without a token of
    its own), then a diagram as written and one of ``body``."""
    quote = ('> [q]: https://e.test/1\n>\n> [q]: https://e.test/2\n>   "T"\n>\n' + _fence(_SPOILT, "> ")
             + "\n>\n" + _fence(body, "> "))
    item = ('- Пункт:\n\n\t[i]: https://e.test/1\n\n\t[i]: https://e.test/2\n\t  "T"\n\n' + _fence(_SPOILT, "\t")
            + "\n\n" + _fence(body, "\t"))
    return quote + "\n\n" + item.replace("\n", "\r\n") + "\r\n"


def test_inside_a_quote_or_item_a_diagram_is_placed_where_marked_took_it(runner):
    """Inside a quote or list item too, what marked read without a token does not move a diagram's place: each
    identical one is corrected in its own lines alone, with its container's marks, tabs and line endings."""
    text = _contained(_SPOILT)
    assert [(row["placed"], row["source"]) for row in mermaid_check.check(text)] == [(True, _SPOILT)] * 4
    result = mermaid_check.repair(text, {1: _MENDED, 3: _MENDED})
    assert (result["applied"], result["rejected"], result["text"]) == ([1, 3], {}, _contained(_MENDED))


def test_a_diagram_in_a_quote_marked_read_in_passes_is_placed_where_its_pass_took_it(runner):
    """A quote with a lazy line is lexed in passes over one list of blocks, and joined as marked joins them they are
    the quote's text: past a repeated definition there, a diagram is placed where its pass took it and corrected in its
    own lines. When marked folds the lazy line into a list it read, rewriting that list and the quote's text, no pass
    read what the quote holds: its diagram is placed only where its own rows fit the text's lines in exactly one place
    outside the lines proved for other tokens. Two identical ones there fit twice: neither is placed, and no
    replacement is written into either."""
    lazy = "> [l]: https://e.test/1\n> [l]: https://e.test/2\nleniwy\n"
    assert [row["placed"] for row in mermaid_check.check(lazy + _fence(_SPOILT, "> "))] == [True]
    result = mermaid_check.repair(lazy + _fence(_SPOILT, "> "), {0: _MENDED})
    assert (result["text"], result["applied"], result["rejected"]) == (lazy + _fence(_MENDED, "> "), [0], {})
    folded = "> - пункт\nленивый\n>\n"
    assert [row["placed"] for row in mermaid_check.check(folded + _fence(_SPOILT, "> "))] == [True]
    result = mermaid_check.repair(folded + _fence(_SPOILT, "> "), {0: _MENDED})
    assert (result["text"], result["applied"], result["rejected"]) == (folded + _fence(_MENDED, "> "), [0], {})
    twice = folded + _fence(_SPOILT, "> ") + "\n>\n" + _fence(_SPOILT, "> ")
    assert [row["placed"] for row in mermaid_check.check(twice)] == [False, False]
    result = mermaid_check.repair(twice, {0: _MENDED, 1: _MENDED})
    assert (result["text"], result["applied"], result["rejected"]) == (twice, [], {"0": "unplaced", "1": "unplaced"})


def test_a_layout_the_chat_lacks_is_judged_as_the_chat_draws_it(runner):
    """The chat's Mermaid registers dagre, swimlane and cose-bilkent. A state diagram that asks for ``elk`` (front
    matter or directive) is drawn without a fallback and fails there, so it is an error; a flowchart falls back to
    dagre and passes, and a diagram after it is read under the page's own settings. A replacement that asks for the
    missing layout never replaces the original; one that asks for dagre does."""
    elk, dagre = "---\nconfig:\n  layout: elk\n---\n", "---\nconfig:\n  layout: dagre\n---\n"
    state = "stateDiagram-v2\n  [*] --> Ready\n  Ready --> [*]"
    bodies = [elk + state, state, '%%{init: {"layout": "elk"}}%%\n' + state, elk + "flowchart LR\n  A --> B",
              dagre + state]
    rows = mermaid_check.check("\n\n".join(map(_fence, bodies)))
    assert [(row["verdict"], row["message"]) for row in rows] == [
        ("error", "Unknown layout algorithm: elk"), ("ok", ""), ("error", "Unknown layout algorithm: elk"), ("ok", ""),
        ("ok", "")]
    broken = "Итог:\n\n" + _fence("stateDiagram-v2\n  [*] --> Ready\n  Ready -->") + "\n\nКонец."
    refused = mermaid_check.repair(broken, {0: elk + state})
    assert (refused["text"], refused["applied"], refused["rejected"]) == (broken, [], {"0": "error"})
    assert mermaid_check.repair(broken, {0: dagre + state})["text"] == broken.replace(
        "stateDiagram-v2\n  [*] --> Ready\n  Ready -->", dagre + state)


def _items(first: str, middle: str, last: str) -> str:
    """Three adjacent list items with a diagram each; the middle one a GFM task item whose loop read a repeated link
    definition after a blank line without a token, so its blocks do not spell its text one after another."""
    return ("- Первый:\n\n" + _fence(first, "  ") + "\n\n- [ ] Второй\n\n  [r]: https://e.test/1\n\n"
            "  [r]: https://e.test/2\n\n" + _fence(middle, "  ") + "\n\n- Третий:\n\n" + _fence(last, "  ")
            + "\n\nКонец.\n")


def test_diagrams_beside_and_inside_a_task_item_are_placed_where_marked_took_them(runner):
    """Marked takes a task item's box out of its text after its loop read it; what that loop took past the box is
    placed from the end of what it read, and the items around it keep their places. One reply's two accepted bodies
    are written and its cyclic Sankey is refused, so that diagram keeps its exact source for the page's fallback."""
    cyclic = "sankey-beta\n\nA,B,10\nB,A,5"
    text = _items(_SPOILT, cyclic, _SPOILT)
    rows = mermaid_check.check(text)
    assert [(row["placed"], row["verdict"], row["source"]) for row in rows] \
        == [(True, "error", _SPOILT), (True, "error", cyclic), (True, "error", _SPOILT)]
    result = mermaid_check.repair(text, {0: _MENDED, 1: "sankey-beta\n\nA,B,10\nB,C,5\nC,A,1", 2: _MENDED})
    assert (result["applied"], result["rejected"], result["text"]) == ([0, 2], {"1": "error"}, _items(_MENDED, cyclic,
                                                                                                         _MENDED))
    single = "- [ ] Пункт\n\n  [t]: https://e.test/1\n\n  [t]: https://e.test/2\n\n" + _fence(_SPOILT, "  ")
    assert mermaid_check.repair(single, {0: _MENDED})["text"] == single.replace("|Рейс (юг)|", '|"Рейс (юг)"|')


def test_a_sankey_is_judged_with_the_flow_its_layout_reads(runner):
    """A Sankey is laid out only when it is drawn, and its layout refuses links that return to a node they left (a
    node's link to itself too): the verdict reads Mermaid's parsed graph, so a cyclic replacement is refused."""
    flow, cycle, loop = "sankey-beta\n\nA,B,10\nB,C,5", "sankey-beta\n\nA,B,10\nB,C,5\nC,A,1", "sankey-beta\n\nA,A,1"
    rows = mermaid_check.check("\n\n".join(_fence(source) for source in (flow, cycle, loop)))
    assert [(row["verdict"], row["message"]) for row in rows] == [
        ("ok", ""), ("error", 'circular link: "A" -> "B" -> "C" -> "A"'), ("error", 'circular link: "A" -> "A"')]
    assert mermaid_check.repair(_fence(cycle), {0: loop})["rejected"] == {"0": "error"}
    assert mermaid_check.repair(_fence(cycle), {0: flow})["text"] == _fence(flow)


def test_an_indented_tilde_fence_takes_its_replacement_as_its_content(runner):
    """Marked keeps a tilde fence's indentation in its content (it compensates only backtick fences): a replacement is
    written as given and reads back as exactly that source."""
    text = "  ~~~mermaid\n  flowchart LR\n    A -->|плохо (x)| B\n  ~~~\n"
    assert [(row["source"], row["verdict"]) for row in mermaid_check.check(text)] \
        == [("  flowchart LR\n    A -->|плохо (x)| B", "error")]
    result = mermaid_check.repair(text, {0: 'flowchart LR\n  A -->|"хорошо (x)"| B'})
    assert (result["applied"], result["text"]) == ([0], '  ~~~mermaid\nflowchart LR\n  A -->|"хорошо (x)"| B\n  ~~~\n')


def test_the_runner_loads_only_nodes_own_modules_and_files_of_the_tree_it_unpacked(runner, tmp_path):
    """jsdom asks for an optional canvas package the archive lacks (``jsdom/lib/jsdom/utils.js``): the runner reads
    it as absent without looking for it anywhere, and every module an ordinary check loads is Node's own, the chat's
    reader (imported as text: its one ``data:`` module, those exact bytes) or a file of the tree it unpacked. A
    resolve hook registered before the runner's own policy (``confine``) sees only what that policy passes on to
    Node's resolution."""
    import base64

    reader = "data:text/javascript;charset=utf-8;base64," + base64.b64encode(
        (mermaid_check.web_dir() / "modules" / "chat_markdown_source.js").read_bytes()).decode("ascii")
    seen, observer = tmp_path / "seen.jsonl", tmp_path / "observer.mjs"
    observer.write_text(
        "import { registerHooks } from 'node:module';\nimport { appendFileSync } from 'node:fs';\n"
        "import { fileURLToPath } from 'node:url';\n"
        "registerHooks({ resolve(specifier, context, nextResolve) {\n"  # every lookup asked of it, found or not
        "  let where = null;\n  try {\n    const resolved = nextResolve(specifier, context);\n"
        "    where = resolved.url.startsWith('file:') ? fileURLToPath(resolved.url) : resolved.url;\n"
        "    return resolved;\n"
        "  } finally { appendFileSync(process.env.SEEN, JSON.stringify([specifier, where]) + '\\n'); }\n} });\n",
        encoding="utf-8")
    env = {**{key: os.environ[key] for key in mermaid_check._KEPT_ENV if os.environ.get(key)}, "SEEN": str(seen)}
    request = json.dumps({"op": "check", "text": _fence("flowchart LR\n  A --> B")}).encode("utf-8")
    with mermaid_check.environment() as env_dir:
        done = subprocess.run([runner, "--import", observer.as_uri(), str(mermaid_check.RUNNER), str(env_dir),
                               str(mermaid_check.web_dir())], input=request, capture_output=True, env=env, timeout=60)
        asked = [row for row in map(json.loads, seen.read_text(encoding="utf-8").splitlines())
                 if row[1] != str(mermaid_check.RUNNER)]  # the runner itself, loaded before its policy
        elsewhere = [row for row in asked if row[1] is None or not row[1].startswith(("node:", "data:"))
                     and not pathlib.Path(row[1]).resolve().is_relative_to(env_dir.resolve())]
    answer = json.loads(done.stdout)
    assert (answer["jsdom"], [row["verdict"] for row in answer["diagrams"]]) == ("loaded", ["ok"]), done.stderr
    assert any(str(where).endswith(str(pathlib.Path("jsdom", "lib", "jsdom", "utils.js"))) for _, where in asked)
    assert elsewhere == [] and "@napi-rs/canvas" not in {specifier for specifier, _ in asked}
    assert [row for row in asked if str(row[1]).startswith("data:")] == [[reader, reader]]  # the reader alone


# --- one repair per text of a step, claimed in the task's own rows ---------------------------------------------------

_REJECTED = "Итог:\n\n" + _fence("flowchart LR\n  A -->|Рейс (юг)| B") + "\n\nКонец."
_FIXED = _REJECTED.replace("|Рейс (юг)|", '|"Рейс (юг)"|')
_REPLY = json.dumps({"diagrams": [{"index": 0, "source": 'flowchart LR\n  A -->|"Рейс (юг)"| B'}]}, ensure_ascii=False)


class _World:
    """The parser and the model as fakes; the task's rows are the real store's."""

    def __init__(self, monkeypatch, *, verdicts=("error",), reply=_REPLY, ask=True):
        self.checks, self.repairs, self.calls, self.verdicts, self.reply = [], [], [], list(verdicts), reply
        self.authors = []  # the earlier call's recorded send each repair was asked on (None: the writing call's own)
        monkeypatch.setattr(mermaid_check, "check", self.check)
        monkeypatch.setattr(mermaid_check, "repair", self.repair)
        monkeypatch.setattr(mermaid_repair, "_held", lambda _ctx: False)
        if ask:
            monkeypatch.setattr(mermaid_repair, "_ask", self.ask)

    def check(self, text):
        self.checks.append(text)
        return [{"index": k, "source": "s", "placed": True, "verdict": verdict, "message": "Parse error on line 2"}
                for k, verdict in enumerate(self.verdicts)]

    def ask(self, _ctx, rejected, claim, author=None):
        try:
            claim(None)  # the transport claims the send just before it leaves (``single_physical_send``)
        except Exception:
            return None  # refused before it left: ``_ask`` reads that as no answer
        self.calls.append([row["index"] for row in rejected])
        self.authors.append(author)
        return self.reply

    def repair(self, text, replacements):
        self.repairs.append(replacements)
        return {"text": _FIXED, "applied": [0], "rejected": {}} if replacements == {0: 'flowchart LR\n  A -->|"Рейс (юг)"| B'} \
            else {"text": text, "applied": [], "rejected": {str(k): "error" for k in replacements}}


def _ctx(root, task_id="t1", llm_call_id="llm-1"):
    return types.SimpleNamespace(task_id=task_id, drive_root=str(root), task_metadata={"root_task_id": task_id},
                                 _current_llm_call_meta={"llm_call_id": llm_call_id, "model": "author/model"},
                                 active_model="author/model", active_use_local=False, active_effort="high")


def _rows(root, task_id="t1"):
    return load_task_result(root, task_id).get(mermaid_repair.KIND) or {}


def _done(root, op_id, texts, task_id="t1"):
    """``texts`` recorded as a done repair's shown words as ``mermaid_repair._repaired`` records them: the task's own
    private source named by the row's key, and a row that holds neither the words nor a handle to them."""
    from ouroboros.artifacts import store_actor_source_bytes

    store_actor_source_bytes(root, task_id, category="context_checkpoints", source_id=mermaid_repair._source(op_id),
                             data=json.dumps(texts, ensure_ascii=False, sort_keys=True).encode("utf-8"), extension="json")
    task_store.patch_handoff(root, task_id, mermaid_repair.KIND, op_id, lambda row: {**(row or {}), "state": "done"})


def _words(root, op_id, texts, task_id="t1"):
    """What the done row ``op_id`` shows for ``texts``, read as the task's own reader reads it."""
    return mermaid_repair._shown(_ctx(root, task_id), task_id, op_id, task_store.handoff_row(root, task_id, op_id), texts)


def test_a_check_whose_window_has_ended_unpacks_nothing_more_and_starts_no_child(monkeypatch):
    """One emission's checks share one deadline (``mermaid_check.Session``): once it has passed, no more of the jsdom
    tree is unpacked and no child starts; the check is unknown (None), never a verdict on a diagram."""
    import time

    from ouroboros.tools import shell_process

    started = []
    monkeypatch.setattr(mermaid_check, "_node", lambda: "node")
    monkeypatch.setattr(shell_process, "contained_popen", lambda *a, **_k: started.append(a))
    with mermaid_check.Session(time.time() - 1) as session:
        assert mermaid_check.current() is session and mermaid_check.check(_REJECTED) is None
    assert (started, mermaid_check.current()) == ([], None)


def test_a_rejected_diagram_is_corrected_once_and_a_replay_reads_the_record(tmp_path, monkeypatch):
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    world = _World(monkeypatch)
    ctx = _ctx(tmp_path)
    assert mermaid_repair.delivered_text(ctx, _REJECTED, field="answer") == _FIXED
    assert world.calls == [[0]] and len(world.checks) == 1
    (op_id, row), = _rows(tmp_path).items()
    assert op_id == mermaid_repair.operation_id("t1", "answer", "llm-1", _REJECTED)
    assert row["state"] == "done" and row["applied"] == [0] and row["claimed_at"]
    assert set(row) <= {"state", "claimed_at", "returned_at", "field", "asked", "applied", "refused", "attempt_id"}
    assert _words(tmp_path, op_id, {"answer": _REJECTED}) == {"answer": _FIXED}
    assert mermaid_repair.delivered_text(ctx, _REJECTED, field="answer") == _FIXED  # a replay of the same step
    assert world.calls == [[0]] and len(world.checks) == 1  # read, never checked or asked again


def test_a_send_without_a_recorded_answer_is_never_repeated(tmp_path, monkeypatch):
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    world = _World(monkeypatch)
    op_id = mermaid_repair.operation_id("t1", "answer", "llm-1", _REJECTED)
    task_store.patch_handoff(tmp_path, "t1", mermaid_repair.KIND, op_id, lambda _row: {"state": "dispatched"})
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _REJECTED
    assert world.calls == [] and world.checks == []


@pytest.mark.parametrize("landed", [False, True])
def test_a_first_copy_shows_corrected_words_only_when_their_row_is_durable(tmp_path, monkeypatch, landed):
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    world = _World(monkeypatch)
    real, writes = task_store.patch_handoff, []

    def patch_handoff(*args):
        writes.append(args[3])
        if len(writes) == 1 or landed:  # the claim; then the done row, landed or not, whose reply is lost
            real(*args)
        if len(writes) > 1:
            raise OSError("the store's reply was lost")

    monkeypatch.setattr(task_store, "patch_handoff", patch_handoff)
    shown = _FIXED if landed else _REJECTED
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == shown
    monkeypatch.setattr(task_store, "patch_handoff", real)
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == shown  # its replay agrees
    assert world.calls == [[0]] and len(writes) == 2
    assert next(iter(_rows(tmp_path).values()))["state"] == ("done" if landed else "dispatched")


@pytest.mark.parametrize("landed", [False, True])
def test_a_result_neither_its_write_nor_a_read_can_place_shows_no_words(tmp_path, monkeypatch, landed):
    """The done row's write loses its reply and the store cannot be read back: neither copy may be shown as the one
    that stands, so the store's error takes the caller's path (the loop keeps the received words); the replay then
    shows what the row holds, once."""
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    world = _World(monkeypatch)
    real_patch, real_row, writes = task_store.patch_handoff, task_store.handoff_row, []

    def patch_handoff(*args):
        writes.append(args[3])
        if len(writes) == 1 or landed:
            real_patch(*args)
        if len(writes) > 1:
            raise OSError("the store's reply was lost")

    def handoff_row(*args):
        if len(writes) > 1:
            raise OSError("the store cannot be read")
        return real_row(*args)

    monkeypatch.setattr(task_store, "patch_handoff", patch_handoff)
    monkeypatch.setattr(task_store, "handoff_row", handoff_row)
    with pytest.raises(OSError, match="reply was lost"):
        mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer")
    monkeypatch.setattr(task_store, "patch_handoff", real_patch)
    monkeypatch.setattr(task_store, "handoff_row", real_row)
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == (_FIXED if landed else _REJECTED)
    assert world.calls == [[0]] and len(writes) == 2


def test_an_answer_nested_past_the_decoders_depth_is_no_correction():
    assert mermaid_repair.replacements_from('{"diagrams": ' + "[" * 100_000 + "]" * 100_000 + "}", {0}) == {}


def test_a_registrations_read_is_made_only_for_words_that_could_hold_a_diagram():
    reads = []

    def read(value):
        def shown_before():
            reads.append(value)
            if isinstance(value, Exception):
                raise value
            return value
        return shown_before

    assert mermaid_repair.unshown(["Готово.", None], read(False)) is False and reads == []  # no fence: no read
    assert mermaid_repair.unshown([None, _REJECTED], read(False)) is True
    assert mermaid_repair.unshown([_REJECTED], read(True)) is False  # already standing: never repaired again
    with pytest.raises(OSError, match="unreadable"):  # proves neither: its error is the caller's, before registration
        mermaid_repair.unshown([_REJECTED], read(OSError("unreadable")), unreadable=ValueError)
    assert mermaid_repair.unshown([_REJECTED], read(OSError("unreadable")), unreadable=(OSError, ValueError)) is None
    assert len(reads) == 4


def test_two_identical_sends_of_one_response_are_two_texts_and_a_replayed_send_is_one(tmp_path, monkeypatch):
    from ouroboros.tool_call_log import invocation_scope

    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    world = _World(monkeypatch)
    ctx = _ctx(tmp_path)
    for call_id in ("call-a", "call-b", "call-a"):
        with invocation_scope({"tool_call_id": call_id}):
            step = mermaid_repair.authoring_step(ctx, emission=True)
            assert step == f"llm-1/{call_id}"
            assert mermaid_repair.delivered_text(ctx, _REJECTED, field="message", step=step) == _FIXED
    assert world.calls == [[0], [0]] and len(_rows(tmp_path)) == 2


def test_identical_answers_of_one_model_call_share_one_repair(tmp_path, monkeypatch):
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    world = _World(monkeypatch)
    for _ in range(2):  # a duplicated finish_task, or the prose answer it repeats
        assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _FIXED
    assert world.calls == [[0]]
    assert mermaid_repair.delivered_text(_ctx(tmp_path, llm_call_id="llm-2"), _REJECTED, field="answer") == _FIXED
    assert world.calls == [[0], [0]]  # the next model call's text is a new text


@pytest.mark.parametrize("verdicts", [(), ("ok",), ("unknown",), ("too_long",), None])
def test_parsing_unknown_or_unchecked_diagrams_never_reach_the_model(tmp_path, monkeypatch, verdicts):
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    world = _World(monkeypatch, verdicts=verdicts or ())
    if verdicts is None:
        monkeypatch.setattr(mermaid_check, "check", lambda _text: None)  # the check could not run
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") is _REJECTED
    assert world.calls == [] and _rows(tmp_path) == {}


def test_an_unplaced_diagram_is_not_asked_about(tmp_path, monkeypatch):
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    world = _World(monkeypatch)
    monkeypatch.setattr(mermaid_check, "check", lambda _text: [
        {"index": 0, "source": "s", "placed": False, "verdict": "error", "message": "m"}])
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") is _REJECTED
    assert world.calls == []


def test_an_unusable_answer_keeps_the_text_and_is_recorded_as_given(tmp_path, monkeypatch):
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    world = _World(monkeypatch, reply="I would rather explain the diagram in words.")
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _REJECTED
    ((op_id, row),) = _rows(tmp_path).items()
    assert row["state"] == "done" and row["applied"] == []
    assert _words(tmp_path, op_id, {"answer": "unread"}) == {"answer": _REJECTED}
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _REJECTED
    assert world.calls == [[0]] and world.repairs == []


def test_a_task_without_a_lifecycle_row_sends_nothing(tmp_path, monkeypatch):
    write_task_result(tmp_path, "other", "running", root_task_id="other")  # a store exists, this task has no row
    world = _World(monkeypatch)
    assert mermaid_repair.delivered_text(_ctx(tmp_path, "ghost"), _REJECTED, field="answer") == _REJECTED
    assert world.calls == []


def test_held_work_checks_and_sends_nothing(tmp_path, monkeypatch):
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    world = _World(monkeypatch)
    monkeypatch.setattr(mermaid_repair, "_held", lambda _ctx: True)
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") is _REJECTED
    assert world.checks == [] and world.calls == []


def test_held_reads_the_tasks_controls_and_time_and_refuses_when_unreadable(tmp_path, monkeypatch):
    """A Stop holds a child's repair as it governs the child (``cancel_intents.immediate_stop_pending``): its own, or a
    cascade over its tree, never a single Stop of its root, which leaves a running child running; its own Wrap up holds
    it too. Then a Pause of its tree, a finalization pass, the task's controls and time; unreadable authority holds."""
    import time

    from ouroboros import cancel_intents, model_wait, owner_pause
    from ouroboros.finalization_timing import finalization_child_scope
    from ouroboros.task_pacing import effective_finalization_reserve_sec

    write_task_result(tmp_path, "root", "running", root_task_id="root")
    write_task_result(tmp_path, "child", "running", root_task_id="root", parent_task_id="root")
    ctx = _ctx(tmp_path, "child")
    ctx.task_metadata = {"root_task_id": "root"}
    fence, control = {}, []
    monkeypatch.setattr(owner_pause, "member_fence", lambda _ctx: fence)
    monkeypatch.setattr(model_wait, "owner_control_reason", lambda: control[0] if control else None)

    def stop(task_id, scope="single", policy="immediate"):
        cancel_intents.request_cancel(tmp_path, task_id, reason="owner Stop", source="test", scope=scope,
                                      requested_stop_policy=policy)
        return mermaid_repair._control(ctx)

    assert mermaid_repair._held(ctx) is False
    for task_id, policy, control_named in (("root", "immediate", ""), ("child", "immediate", "cancelled"),
                                           ("child", "finalize_then_cancel", "finalize_requested")):
        assert stop(task_id, policy=policy) == control_named, (task_id, policy)
        cancel_intents.settle_intent(tmp_path, task_id, outcome="test")
    assert mermaid_repair._held(ctx) is False
    fence.update(state="paused")
    assert mermaid_repair._held(ctx) is True
    fence.clear()
    with finalization_child_scope():
        assert mermaid_repair._held(ctx) is True
    for reason in ("finalize_requested", "deadline", "absolute_ceiling"):  # Wrap up, the task's deadline or ceiling
        control[:] = [reason]
        assert mermaid_repair._held(ctx) is True, reason
    control.clear()
    reserve = effective_finalization_reserve_sec(ctx)
    ctx.deadline_ts = time.time() + reserve - 1  # the answer's own reserve has begun: no time for a repair
    assert mermaid_repair._held(ctx) is True
    ctx.deadline_ts = time.time() + reserve + 3600
    assert mermaid_repair._held(ctx) is False and mermaid_repair._window(ctx) == mermaid_repair._DEADLINE_SEC
    monkeypatch.setattr(model_wait, "owner_control_reason", lambda: (_ for _ in ()).throw(OSError("unreadable")))
    assert mermaid_repair._held(ctx) is True
    monkeypatch.setattr(model_wait, "owner_control_reason", lambda: None)
    projection = tmp_path / "state" / "cancel_intents.json"
    kept = projection.read_bytes()
    projection.write_text("{not json", encoding="utf-8")
    assert mermaid_repair._held(ctx) is True
    projection.write_bytes(kept)
    assert mermaid_repair._held(ctx) is False
    assert stop("root", scope="cascade") == "cancelled" and mermaid_repair._held(ctx) is True  # it governs the tree


# --- the one call: tools-free, the authoring route, the task's accounting, controls propagate -----------------------

@pytest.fixture
def transport(tmp_path, monkeypatch):
    """``_ask`` with its connection seams stubbed and ``chat_observed`` standing in for the provider send."""
    from ouroboros import llm, llm_observability, llm_routing, model_concurrency
    from ouroboros.transport_custody import single_send_claim
    from ouroboros.usage_accounting import (PhysicalAttemptPreconditionFailed, current_physical_attempt_predicate,
                                            current_usage_scope, usage_scope)
    from ouroboros.usage_origin import UsageScope

    sent = types.SimpleNamespace(calls=[], raise_=None, request=_AS_WRITTEN, refused=[])

    def chat_observed(_client, **kwargs):
        # the final candidate's predicate, then the claim, as ``execute_physical_attempt`` orders them
        if (admit := current_physical_attempt_predicate()) is not None and admit(sent.request) is False:
            sent.refused.append(sent.request)
            raise PhysicalAttemptPreconditionFailed("physical candidate precondition rejected dispatch",
                                                    attempt_id="attempt-refused")
        single_send_claim()(None)  # the claim precedes the dispatch
        sent.calls.append({**kwargs, "scope": current_usage_scope()})
        if sent.raise_ is not None:
            raise sent.raise_
        return {"role": "assistant", "content": [{"type": "text", "text": _REPLY}]}, {}

    monkeypatch.setattr(llm_observability, "chat_observed", chat_observed)
    monkeypatch.setattr(llm, "LLMClient", lambda: object())
    monkeypatch.setattr(model_concurrency, "model_call_scope", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(llm_routing, "resolve_target", lambda model: model)
    monkeypatch.setattr(llm_routing, "target_connection_identity", lambda target: f"conn:{target}")
    monkeypatch.setattr(llm_routing, "expect_connection", lambda *a: contextlib.nullcontext())
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    _World(monkeypatch, ask=False)
    with usage_scope(UsageScope(drive_root=tmp_path, task_id="t1", root_task_id="t1")):
        yield sent


def test_the_repair_is_one_tools_free_call_of_the_authoring_route_accounted_to_the_task(tmp_path, transport):
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS

    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _FIXED
    (call,) = transport.calls
    assert call["call_type"] == "mermaid_repair" and call["tools"] is None and call["model"] == "author/model"
    assert call["model_role"] == "main" and call["model_account_override"] is None and "processing_preference" in call
    assert call["use_local"] is False and call["reasoning_effort"] == "high" and call["wait_for_resources"] is False
    assert call["max_tokens"] == MAIN_REPLY_RESERVE_TOKENS and call["task_id"] == "t1"
    assert call["scope"].source == "mermaid_repair" and call["scope"].task_id == "t1"
    (message,) = call["messages"]
    assert "Parse error on line 2" in message["content"] and '"index": 0' in message["content"]
    assert next(iter(_rows(tmp_path).values()))["state"] == "done"


_CONTROLS = ["budget_pause", "stop", "wrap_up", "task_deadline", "unreadable_controls", "money", "billing_authority",
             "control_authority"]


@pytest.mark.parametrize("control", _CONTROLS)
def test_the_tasks_controls_and_refusals_reach_their_owners_and_the_send_is_never_repeated(tmp_path, transport,
                                                                                           monkeypatch, control):
    from ouroboros import model_wait
    from ouroboros.budget_pause import BudgetPauseRequested
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.usage_accounting import BudgetExceeded
    from ouroboros.usage_ledger import BillingAuthorityUnavailable, ControlAuthorityUnavailable

    beyond = {"wrap_up": "finalize_requested", "task_deadline": "deadline"}.get(control)  # what the task itself meets
    monkeypatch.setattr(model_wait, "owner_control_reason", lambda: (_ for _ in ()).throw(OSError("unreadable"))
                        if control == "unreadable_controls" else beyond)
    transport.raise_ = {
        "budget_pause": BudgetPauseRequested({"pause_id": "p1", "rail": "root"}),
        "stop": ModelWaitInterrupted("cancelled"), "wrap_up": ModelWaitInterrupted("finalize_requested"),
        "task_deadline": ModelWaitInterrupted("deadline"), "unreadable_controls": ModelWaitInterrupted("deadline"),
        "money": BudgetExceeded("the task's limit is reached"),
        "billing_authority": BillingAuthorityUnavailable("the billing authority is unreadable"),
        "control_authority": ControlAuthorityUnavailable("the dispatch fence is unreadable"),
    }[control]
    with pytest.raises(type(transport.raise_)):
        mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer")
    assert [row["state"] for row in _rows(tmp_path).values()] == ["dispatched"]
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _REJECTED  # its replay
    assert len(transport.calls) == 1


@pytest.mark.parametrize("ending", ["its_own_window", "its_one_attempt", "a_busy_ledger", "the_provider"])
def test_a_repair_ended_by_its_own_bounds_or_a_failure_shows_the_words_as_written(tmp_path, transport, monkeypatch,
                                                                                  ending):
    from ouroboros import model_wait
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.usage_accounting import PhysicalAttemptLimitExceeded
    from ouroboros.usage_ledger import UsageLockUnavailable

    monkeypatch.setattr(model_wait, "owner_control_reason", lambda: None)  # the task itself still has its time
    transport.raise_ = {"its_own_window": ModelWaitInterrupted("deadline"),  # neither ends the task's turn
                        "its_one_attempt": PhysicalAttemptLimitExceeded("physical attempt limit exhausted (1/1)"),
                        "a_busy_ledger": UsageLockUnavailable("usage lock busy", reason="contention"),
                        "the_provider": RuntimeError("no")}[ending]
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _REJECTED
    assert [row["state"] for row in _rows(tmp_path).values()] == ["dispatched"]  # sent, never answered
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _REJECTED  # its replay
    assert len(transport.calls) == 1


def test_the_repair_waits_only_while_the_task_keeps_time_for_its_answer(tmp_path, transport):
    import time

    from ouroboros.task_pacing import effective_finalization_reserve_sec

    ctx = _ctx(tmp_path)
    ctx.deadline_ts = time.time() + effective_finalization_reserve_sec(ctx) + 30
    assert mermaid_repair.delivered_text(ctx, _REJECTED, field="answer") == _FIXED
    (call,) = transport.calls
    assert call["caller_deadline_ts"] <= ctx.deadline_ts - effective_finalization_reserve_sec(ctx)
    assert 0 < call["timeout"] <= 30


# The physical candidate the stubbed provider would send (``llm_attempt._attempt_request``), and the record of the call
# that wrote earlier words as its settled attempt left it (``llm_observability._remember_llm_call``).
_AS_WRITTEN = types.SimpleNamespace(provider="claudexor", model="claudexor::writer-model",
                                    physical_context=types.SimpleNamespace(dispatch_account="auto"),
                                    processing_preference="")
_WRITER_META = {"llm_call_id": "llm-writer", "model": "author/model", "use_local": False,
                "physical_provider": "claudexor", "physical_model": "claudexor::writer-model",
                "dispatch_account": "auto", "processing_preference": "",
                "requested_profile": "observed-account", "observed_route": {"credentialProfileId": "observed-account"}}


def _sent(**changes):
    return types.SimpleNamespace(**{**vars(_AS_WRITTEN), **changes})


@pytest.mark.parametrize("change", ["none", "revoked", "replacement", "changed at dispatch", "writer unproved"])
def test_a_current_answer_only_buys_its_ruled_leads_repair_on_the_same_approved_recipient(tmp_path, monkeypatch,
                                                                                       transport, change):
    from ouroboros import route_choice, route_rules, routing_policy

    route = {"model": "openai-compatible::diagram-fixture", "use_local": False}
    recipient = {"provider": "openai-compatible", "connection": "", "endpoint": "https://diagram.invalid/v1",
                 "account": "api:fixture#r1", "sdk_account": {}}
    grant = (None if change == "revoked" else {**recipient, "account": "api:fixture#r2"}
             if change == "replacement" else recipient)
    monkeypatch.setattr(routing_policy, "_lead_grant", lambda selected, _settings: grant if selected == route else None)
    monkeypatch.setattr(routing_policy, "active_profile", lambda: ("active", {}))
    ctx = _ctx(tmp_path)
    ctx.task_metadata.update({route_choice.LEAD_KEY: {"source": "rules", **route},
                              route_rules.INTENT_KEY: {"revision": "r1", "room": "", "decided": "selected"},
                              route_rules.APPROVAL_KEY: routing_policy._approval(route, recipient)})
    account = recipient["account"]
    ctx._current_llm_call_meta.update(model=route["model"], use_local=False, physical_provider="openai-compatible",
                                     physical_model="diagram-fixture", dispatch_account=account,
                                     processing_preference="")
    if change == "writer unproved":
        ctx._current_llm_call_meta.pop("dispatch_account")
    transport.request = _sent(provider="openai-compatible", model="diagram-fixture",
                              physical_context=types.SimpleNamespace(dispatch_account=(
                                  "api:fixture#r2" if change in ("replacement", "changed at dispatch") else account)))

    # The immediate display path passes no explicit author. The actual repair must use the current response's
    # recorded send and the standing lead grant, not infer either from the live model string.
    shown = mermaid_repair.delivered_text(ctx, _REJECTED, field="answer")
    if change == "none":
        [sent] = transport.calls
        assert (shown, sent["model"], sent["model_role"], sent["tools"]) == (_FIXED, route["model"], "lead", None)
        assert [row["state"] for row in _rows(tmp_path).values()] == ["done"]
    else:
        assert (shown, transport.calls, _rows(tmp_path)) == (_REJECTED, [], {})
        assert transport.refused == ([transport.request] if change == "changed at dispatch" else [])


@pytest.mark.parametrize("send", ["as_written", "on_another_account", "on_another_connection", "on_another_model",
                                  "at_another_tier", "writer_unknown", "writer_incomplete"])
def test_earlier_words_buy_their_repair_only_on_their_writers_recorded_send_as_it_went(tmp_path, transport, send):
    """Words an earlier call wrote and a later one chose (``author``) carry that call's send as its settled attempt
    recorded it (``mermaid_repair.authoring_route``), never re-read from settings: an Auto account stays ``auto`` and
    the account Auto observed is not kept. The repair is asked on the writer's model and effort, binds live as any
    repair, and its own final candidate leaves only as the writer's went (``_sent_as``, checked before the claim). On
    another account, connection, physical model or tier the send is refused there: nothing is claimed or bought, the
    words go as written, and a replay finds no row. An unknown or partial writer is checked and never asked."""
    writer = types.SimpleNamespace(_current_llm_call_meta=dict(_WRITER_META), active_effort="low")
    if send == "writer_incomplete":
        writer._current_llm_call_meta.pop("dispatch_account")
    author = {} if send == "writer_unknown" else mermaid_repair.authoring_route(writer)
    transport.request = {
        "on_another_account": _sent(physical_context=types.SimpleNamespace(dispatch_account="pin:another-profile")),
        "on_another_connection": _sent(provider="openrouter", model="anthropic/writer-model",
                                       physical_context=types.SimpleNamespace(dispatch_account="api:openrouter#r2")),
        "on_another_model": _sent(model="claudexor::another-model"),
        "at_another_tier": _sent(processing_preference="priority"),
    }.get(send, _AS_WRITTEN)
    chooser = _ctx(tmp_path, llm_call_id="llm-chooser")  # another call, another model, chooses them
    chooser._current_llm_call_meta["model"], chooser.active_model = "chooser/model", "chooser/model"
    shown = mermaid_repair.delivered_text(chooser, _REJECTED, field="answer", step="llm-writer", author=author)
    if send in {"writer_unknown", "writer_incomplete"}:
        assert (author, shown, transport.calls, transport.refused, _rows(tmp_path)) == ({}, _REJECTED, [], [], {})
        return
    assert author == {"step": "llm-writer", "model": "author/model", "use_local": False, "provider": "claudexor",
                      "physical_model": "claudexor::writer-model", "dispatch_account": "auto",
                      "processing_preference": "", "effort": "low"}  # no observed Auto account, no live setting
    if send == "as_written":
        (call,) = transport.calls
        assert (shown, call["model"], call["reasoning_effort"], call["model_account_override"]) == (
            _FIXED, "author/model", "low", None)
        assert list(_rows(tmp_path)) == [mermaid_repair.operation_id("t1", "answer", "llm-writer", _REJECTED)]
        return
    assert (shown, transport.calls, transport.refused, _rows(tmp_path)) == (_REJECTED, [], [transport.request], {})
    replayed = mermaid_repair.delivered_text(chooser, _REJECTED, field="answer", step="llm-writer", replay=True)
    assert replayed == _REJECTED


def test_a_late_results_exact_route_reading_sends_nothing(tmp_path, transport):
    ctx = _ctx(tmp_path)
    ctx._late_report_ref = "0" * 32  # its sends are only the source route's own (``extension_late_result``)
    assert mermaid_repair.delivered_text(ctx, _REJECTED, field="answer") == _REJECTED
    assert transport.calls == [] and _rows(tmp_path) == {}


def test_without_a_task_scope_no_call_is_made(tmp_path, monkeypatch):
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    _World(monkeypatch, ask=False)
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _REJECTED
    assert _rows(tmp_path) == {}


# --- the task's real wait ends a sent call: its window or a control, the attempt kept on record ----------------------

_REAL_HELD = mermaid_repair._held


def real_route(monkeypatch, root):
    """``_ask``'s own path (``chat_observed``, ``LLMClient.chat`` under ``caller_deadline_scoped`` and
    ``model_waitable``, the ledger's ``execute_physical_attempt`` with the claim) down to the provider's send, the one
    fake: it awaits its answer polling ``model_poll_control`` and, once a control answers, ends as the Claudexor route
    does (``llm_claudexor``: a typed interruption after dispatch)."""
    import time

    from ouroboros import llm, llm_routing
    from ouroboros import usage_accounting as ua
    from ouroboros.llm_claudexor import ClaudexorModelError
    from tests._shared import saved_settings

    saved_settings(monkeypatch, root, OUROBOROS_MODEL_FALLBACKS="")
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    state = types.SimpleNamespace(sends=[], seen=[], reply=_REPLY, during=None)

    def chat_remote(_self, target, _messages, _tools, _effort, _max_tokens, _tool_choice, _temperature=None, *,
                    model_poll_control=None, model_role="", **_kw):
        scope = ua.current_usage_scope()

        def send():
            state.sends.append(scope.source)
            ends = time.monotonic() + 10
            while state.reply is None:
                if state.during is not None:
                    state.during()
                reason = model_poll_control() if model_poll_control is not None else None
                if reason:
                    state.seen.append(reason)
                    error = ClaudexorModelError({"code": "model_operation_interrupted", "message": "interrupted",
                                                 "context": {"control_reason": reason}}, model_role=model_role)
                    error.control_reason = reason
                    raise error
                assert time.monotonic() < ends, "no control ended the wait"
                time.sleep(0.01)
            return {"role": "assistant", "content": state.reply}

        request = ua.AttemptRequest(model=target["model"], provider="openrouter", reservation_usd=1.0,
                                    drive_root=scope.drive_root, task_id=scope.task_id,
                                    root_task_id=scope.root_task_id, source=scope.source)
        message = ua.execute_physical_attempt(request, send, extractor=lambda _reply: (
            {"prompt_tokens": 1, "completion_tokens": 1}, 0.0, True))
        return message, {"prompt_tokens": 1, "completion_tokens": 1, "finish_reason": "stop"}

    monkeypatch.setattr(llm.LLMClient, "_resolve_remote_target", lambda _self, name: {"provider": "openrouter",
                                                                                      "model": name})
    monkeypatch.setattr(llm.LLMClient, "_chat_remote", chat_remote)
    monkeypatch.setattr(llm_routing, "resolve_target", lambda name: {"provider": "openrouter", "model": name})
    monkeypatch.setattr(llm_routing, "target_connection_identity", lambda _target: ("openrouter", ""))
    monkeypatch.setattr(llm_routing, "expect_connection", lambda *a: contextlib.nullcontext())
    return state


@pytest.fixture
def chain(tmp_path, monkeypatch):
    """``real_route`` in the task frame a worker binds: its usage scope and its ``TaskModelWait``."""
    from ouroboros import model_wait
    from ouroboros.usage_accounting import usage_scope
    from ouroboros.usage_origin import UsageScope

    state = real_route(monkeypatch, tmp_path)
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    _World(monkeypatch, ask=False)
    monkeypatch.setattr(mermaid_repair, "_held", _REAL_HELD)
    with usage_scope(UsageScope(drive_root=tmp_path, task_id="t1", root_task_id="t1")), \
            model_wait.task_model_wait_scope(task={"id": "t1", "root_task_id": "t1"}, drive_root=tmp_path,
                                             event_queue=None, worker_slot_held=True):
        yield state


def _attempts(root):
    from tests._usage_store_testing import ledger_rows

    return [row for row in ledger_rows(root) if row.get("kind") == "attempt"]


def test_a_repair_through_the_real_wait_names_its_settled_attempt(tmp_path, chain):
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _FIXED
    (row,), (attempt,) = _rows(tmp_path).values(), _attempts(tmp_path)
    assert (row["state"], row["attempt_id"], attempt["state"]) == ("done", attempt["attempt_id"], "settled")
    assert chain.sends == ["mermaid_repair"] and chain.seen == []


def test_its_own_window_ends_a_sent_repair_and_its_unknown_attempt_stays_named(tmp_path, chain, monkeypatch):
    """The window reaches the wait only as ``_ask``'s ``caller_deadline_ts`` (``caller_deadline_scoped`` →
    ``TaskModelWait``); the task itself keeps its time, so the words go as written and nothing is sent again.

    The bound is split by phase, never raced on the wall clock: a real window covers the check, the reservation
    and the row's one physical claim, and only then a local calendar clock — this call's scoped
    ``deadline_utils.utc_now``, which ``seconds_until`` reads for ``caller_deadline_ts`` — steps past it inside
    the sent provider. A sub-second bound raced the reservation on a loaded machine and left the row unclaimed
    (``sends=[]``: nothing was ever sent, the case under test never happened). The fixture's bounded poll keeps
    the negative control: without the caller's deadline the wait still ends by its own assert, never by
    waiting on resource exhaustion."""
    import datetime

    from ouroboros import deadline_utils

    monkeypatch.setattr(mermaid_repair, "_DEADLINE_SEC", 30.0)
    chain.reply = None  # the provider never answers
    real_utc_now, sent = deadline_utils.utc_now, [False]

    def utc_now():  # a local calendar clock: real while the send is prepared, past once it has started
        return real_utc_now() + datetime.timedelta(seconds=60.0) if sent[0] else real_utc_now()

    monkeypatch.setattr(deadline_utils, "utc_now", utc_now)
    chain.during = lambda: sent.__setitem__(0, True)  # the sent call itself advances it
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _REJECTED
    (row,), (attempt,) = _rows(tmp_path).values(), _attempts(tmp_path)
    assert chain.seen == ["deadline"] and (row["state"], attempt["state"]) == ("dispatched", "unresolved")
    assert row["attempt_id"] == attempt["attempt_id"] and attempt["source"] == "mermaid_repair"
    from ouroboros.usage_accounting import usage_breakdown  # the task's own money read finds it open, never final
    task = usage_breakdown(tmp_path, root_task_id="t1", task_id="t1")
    assert (task["non_final_rows"], task["cost_final"], task["attempt_counts"]) == (1, False, {"unresolved": 1})
    assert load_task_result(tmp_path, "t1")["status"] == "running"  # the task outlives its repair's bound
    chain.reply = _REPLY
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _REJECTED  # its replay
    assert len(chain.sends) == 1 and len(_attempts(tmp_path)) == 1


def test_a_stop_during_a_sent_repair_reaches_its_owner_as_that_control_alone(tmp_path, chain):
    """The owner meets the Stop itself, the repair's attempt only as a ledger id: its capture and chain stay the
    repair's (its row, its ledger row), so nothing reads its unknown send as its author's answer."""
    from ouroboros import cancel_intents
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.transport_custody import outcome_unknown_on_chain

    def stop():
        if not cancel_intents.cancel_pending(tmp_path, "t1"):
            cancel_intents.request_cancel(tmp_path, "t1", requested_stop_policy=cancel_intents.STOP_POLICY_IMMEDIATE)

    chain.reply, chain.during = None, stop
    with pytest.raises(ModelWaitInterrupted) as met:
        mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer")
    (row,), (attempt,) = _rows(tmp_path).values(), _attempts(tmp_path)
    control = met.value
    assert (control.control_reason, control.ledger_attempt_ids, chain.seen) == ("cancelled", [row["attempt_id"]],
                                                                               ["cancelled"])
    assert (row["state"], attempt["attempt_id"], attempt["state"]) == ("dispatched", row["attempt_id"], "unresolved")
    assert not hasattr(control, "physical_attempt_capture") and control.previous_error is None
    assert (control.__cause__, control.__suppress_context__, outcome_unknown_on_chain(control)) == (None, True, False)
    assert mermaid_repair.delivered_text(_ctx(tmp_path), _REJECTED, field="answer") == _REJECTED  # its replay
    assert len(chain.sends) == 1 and len(_attempts(tmp_path)) == 1


# --- the call asks what its author's send asked: role, account, tier, effort, through the host's own resolvers ----

_FALLBACK = {"OUROBOROS_PROCESSING_PREFERENCE": "", "OUROBOROS_MODEL_FALLBACKS": "fallback/model",
             "OUROBOROS_MODEL_PROCESSING_PREFERENCES": json.dumps({"main": "standard", "fallback": ["economy"]})}
_SENDS = {  # settings, metadata, the step's acting role (live fit or cold-restored), its route, the wait card, what was asked
    "main_with_the_works_tier": (
        {"OUROBOROS_MODEL": "author/model", "OUROBOROS_PROCESSING_PREFERENCE": "economy",
         "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main": "standard"}'},
        "confirmed", ("main", ""), ("author/model", False), {},
        {"model": "author/model", "use_local": False, "model_role": "main", "account": None, "processing": "fast"}),
    "main_with_legacy_fast": (
        {"OUROBOROS_MODEL": "author/model", "OUROBOROS_PROCESSING_PREFERENCE": "economy",
         "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main": "standard"}'},
        "legacy", ("main", ""), ("author/model", False), {},
        {"model": "author/model", "use_local": False, "model_role": "main", "account": None, "processing": "standard"}),
    "local_main_with_its_rooms_tier": (
        {"OUROBOROS_PROCESSING_PREFERENCE": "", "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main": "standard"}'},
        {"processing": {"source": "room", "tier": "economy"}}, ("main", ""), ("local/model", True), {},
        {"model": "", "use_local": True, "model_role": "main", "account": None, "processing": "economy"}),
    "a_fallback_rows_step": (_FALLBACK, {}, ("fallback:0", ""), ("fallback/model", False), {},
                             {"model": "fallback/model", "use_local": False, "model_role": "fallback:0", "account": None,
                              "processing": "economy"}),
    "a_cold_restored_fallback_actor": (_FALLBACK, {}, ("", "fallback:0"), ("fallback/model", False), {},
                                       {"model": "fallback/model", "use_local": False, "model_role": "fallback:0",
                                        "account": None, "processing": "economy"}),
    "a_fallback_step_beside_mains_card_choice": (
        _FALLBACK, {}, ("fallback:0", ""), ("fallback/model", False),
        {"main": {"model": "owner/main-choice", "use_local": False, "model_account_override": "acct-main"}},
        {"model": "fallback/model", "use_local": False, "model_role": "fallback:0", "account": None, "processing": "economy"}),
    "the_card_choice_for_the_acting_row": (
        _FALLBACK, {}, ("fallback:0", ""), ("owner/row-choice", False),
        {"fallback:0": {"model": "owner/row-choice", "use_local": False, "model_account_override": "acct-row"}},
        {"model": "owner/row-choice", "use_local": False, "model_role": "fallback:0", "account": "acct-row",
         "processing": "economy"}),
    "a_configured_api_child": (
        {"OUROBOROS_PROCESSING_PREFERENCE": "fast"}, "configured", ("", ""), ("openai::same-model", False), {},
        {"model": "openai::same-model", "use_local": False, "model_role": "subagent:critic", "account": "",
         "processing": "economy"}),
}


@pytest.mark.parametrize("case", list(_SENDS))
def test_the_repair_asks_what_its_author_asked(tmp_path, monkeypatch, case):
    """The real chat seam down to the transport (binding, tier, wait card and effort are the host's own); only the
    route's connection check and the provider's send are stood in for. An observed Auto account is never a pin."""
    from ouroboros import llm_routing, model_wait
    from ouroboros.llm import LLMClient
    from ouroboros.task_pacing import wrapup_model_options
    from ouroboros.transport_custody import single_send_claim
    from ouroboros.usage_accounting import usage_scope
    from ouroboros.usage_origin import UsageScope

    settings, metadata, (fit_role, restored_role), (model, use_local), card, asked = _SENDS[case]
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    target = {"provider": "openrouter", "model": model}
    if metadata in ("confirmed", "legacy"):
        from ouroboros import provider_connections, route_choice

        revision = f"api:{provider_connections.api_connection_for_model(model, False)}#" + "a" * 32
        monkeypatch.setattr(provider_connections, "live_connection_account", lambda _model: revision)
        target["dispatch_account"] = revision
        place = [model, use_local] if metadata == "confirmed" else None
        metadata = {"processing": route_choice.processing_carrier("owner", "fast", place, connection=revision)}
    if metadata == "configured":
        from ouroboros.subagent_runtime import select_subagent_snapshot
        from tests.test_processing_preferences import actor_settings

        snapshot, _ = select_subagent_snapshot(actor_settings("economy"), subagent_id="critic")
        metadata = {"configured_subagent": snapshot, "delegation_role": "subagent"}
    sent = []

    def answer(row):
        single_send_claim()(None)  # the claim precedes the dispatch
        sent.append(row)
        return {"role": "assistant", "content": _REPLY}, {}

    monkeypatch.setattr(LLMClient, "_resolve_remote_target", lambda _self, name: {**target, "model": name})
    monkeypatch.setattr(LLMClient, "_chat_remote", lambda _self, target, _m, _t, effort, *_a, model_role="",
                        model_account_override=None, **_k: answer({
                            "model": target["model"], "use_local": False, "model_role": model_role,
                            "account": model_account_override, "processing": target["processing_preference"],
                            "effort": effort}))
    monkeypatch.setattr(LLMClient, "_chat_local", lambda _self, *_a, model_role="", reasoning_effort=None,
                        processing_preference=None, **_k: answer({
                            "model": "", "use_local": True, "model_role": model_role, "account": None,
                            "processing": processing_preference, "effort": reasoning_effort}))
    monkeypatch.setattr(llm_routing, "target_connection_identity", lambda target: f"conn:{target}")
    monkeypatch.setattr(llm_routing, "expect_connection", lambda *a: contextlib.nullcontext())
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    _World(monkeypatch, ask=False)
    ctx = _ctx(tmp_path)
    ctx.task_metadata = {"root_task_id": "t1", **metadata}
    ctx.active_model, ctx.active_use_local = model, use_local
    ctx._current_llm_call_meta.update(model=model, use_local=use_local, dispatch_account="observed-auto")
    ctx.context_fit_plan = types.SimpleNamespace(model_role=fit_role) if fit_role else None
    ctx._restored_context_model_role = restored_role or None
    with model_wait.task_model_wait_scope(task={"id": "t1"}, drive_root=tmp_path, event_queue=None,
                                          worker_slot_held=False, owner_control=lambda: None) as waiter, \
            usage_scope(UsageScope(drive_root=tmp_path, task_id="t1", root_task_id="t1")):
        waiter.overrides = card
        author = wrapup_model_options(types.SimpleNamespace(tools=types.SimpleNamespace(_ctx=ctx), model_role="",
                                                            active_model=model, active_use_local=use_local))
        assert mermaid_repair.delivered_text(ctx, _REJECTED, field="answer") == _FIXED
    # What is expected here is what the same owner's wrap-up send binds (``task_pacing.wrapup_model_options``).
    assert (author["model_role"], author["model_account_override"], author["processing_preference"]) == (
        asked["model_role"], asked["account"], asked["processing"])
    assert sent == [{**asked, "effort": "high"}]  # the step's own effort, never the service default


# --- where new authored texts leave the work ---------------------------------------------------------------------------

@pytest.fixture
def shown(monkeypatch):
    seen = []

    def delivered_text(_ctx, text, *, field, step=None, replay=False):
        seen.append((field, step, text))
        return f"shown {field}"

    def delivered_fields(_ctx, texts, *, step=None, replay=False):  # one emission's fields, one request
        seen.append((tuple(texts), step, tuple(texts.values())))
        return {field: f"shown {field}" for field in texts}

    monkeypatch.setattr(mermaid_repair, "delivered_text", delivered_text)
    monkeypatch.setattr(mermaid_repair, "delivered_fields", delivered_fields)
    return seen


def test_each_send_user_message_call_is_its_own_text(tmp_path, shown):
    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tools.control import _send_user_message

    class _Queue(list):
        put = put_nowait = list.append

    ctx = types.SimpleNamespace(current_chat_id=123, pending_events=[], drive_root=tmp_path, task_id="t-live",
                                task_metadata={"root_task_id": "t-live"}, event_queue=_Queue(),
                                drive_logs=lambda: tmp_path, _current_llm_call_meta={"llm_call_id": "llm-1"})
    for call_id in ("call-a", "call-b"):
        with invocation_scope({"tool_call_id": call_id}):
            assert "accepted for delivery" in _send_user_message(ctx, "same words")
    assert [step for _field, step, _text in shown] == ["llm-1/call-a", "llm-1/call-b"]
    assert [frame["text"] for frame in ctx.event_queue] == ["shown message", "shown message"]


def test_finish_task_stages_its_answer_as_written_and_checks_nothing(monkeypatch, shown):
    from ouroboros.tools import control_runtime

    staged = []
    monkeypatch.setattr(control_runtime, "completion_request", lambda _ctx, args: (dict(args), ""))
    monkeypatch.setattr(control_runtime, "_stage_checked_completion",
                        lambda _ctx, request, **_k: staged.append(request) or "staged")
    assert control_runtime._finish_task(object(), "finish", answer="the answer") == "staged"
    assert control_runtime._finish_task(object(), "finish", answer_sha256="ab" * 32) == "staged"
    assert [row["answer"] for row in staged] == ["the answer", None]
    assert shown == []  # its diagrams wait for the consumer's choice (``loop._first_display``)


@pytest.mark.parametrize("policy", ["cancel", "finalize"])
def test_a_stop_or_wrap_up_decides_before_a_pause_as_the_wait_reads_them(tmp_path, policy):
    from ouroboros import cancel_intents, owner_pause

    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    ctx = _ctx(tmp_path)
    owner_pause.install_fence(tmp_path, "t1", request_id="pause")
    assert mermaid_repair._control(ctx) == owner_pause.RAIL_OWNER_PAUSE
    cancel_intents.request_cancel(tmp_path, "t1", requested_stop_policy=getattr(
        cancel_intents, "STOP_POLICY_FINALIZE" if policy == "finalize" else "STOP_POLICY_IMMEDIATE"))
    assert mermaid_repair._control(ctx) == {"cancel": "cancelled", "finalize": "finalize_requested"}[policy]


def test_a_main_message_is_shown_as_delivered_and_keyed_by_its_request(tmp_path, monkeypatch, shown):
    import copy

    from ouroboros import presence_owner_contact

    captured = {}
    write_task_result(tmp_path, "wake", "running", root_task_id="wake")  # read and frozen alike, as one row is
    monkeypatch.setattr("ouroboros.task_store.patch_document", lambda _root, _task_id, updater: updater(
        {"owner_contacts": {}}))
    monkeypatch.setattr("supervisor.terminal_delivery.register_pending_delivery", lambda _root, event, **_k: True)
    monkeypatch.setattr("ouroboros.tools.owner_delivery.deliver_owner_event",
                        lambda _ctx, event, **_k: captured.setdefault("event", copy.deepcopy(event)) or "deferred")
    ctx = types.SimpleNamespace(task_id="wake", task_metadata={}, current_chat_id=1, drive_root=tmp_path,
                                pending_events=[])
    presence_owner_contact.send_main_message(ctx, _REJECTED, {"task_id": "source"}, "req-1")
    key, _fingerprint = presence_owner_contact.contact_identity("wake", "message", {"text": _REJECTED}, "req-1")
    assert shown == [("message", f"main:{key}", _REJECTED)] and captured["event"]["text"] == "shown message"


def test_a_question_and_its_stake_are_shown_as_delivered_and_keyed_by_the_quiz(tmp_path, monkeypatch, shown):
    from ouroboros.owner_quiz import quiz_states
    from ouroboros.tools import owner_delivery
    from ouroboros.tools.core_artifacts import _escalate
    from tests._delegate_start_shared import _ctx as tool_ctx

    write_task_result(tmp_path, "root", "running", root_task_id="root")
    delivered = []
    monkeypatch.setattr(owner_delivery, "deliver_owner_event", lambda _ctx, event: delivered.append(event) or "queued")
    assert _escalate(tool_ctx(tmp_path, "root"), question=_REJECTED, stake="The plan", assumption="Keep going",
                     request_id="pick").startswith("OK:")
    quiz_id = delivered[0]["quiz_id"]
    assert shown == [(("question", "stake"), f"quiz:{quiz_id}", (_REJECTED, "The plan"))]
    assert quiz_states(tmp_path, "root")[quiz_id]["question"] == "shown question"
