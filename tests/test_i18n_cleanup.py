"""The one cleaning of dictionaries made while names, addresses and amounts still counted as interface labels
(ouroboros/i18n_cleanup.py). ``ui_dictionary_7_14_8.json`` is what 7.14.8 itself wrote: a dictionary and its queue."""
from __future__ import annotations

import ast
import itertools
import json
import pathlib
import re
import shutil

import pytest

from ouroboros import i18n_cleanup as cleanup
from ouroboros import i18n_memory as memory
from ouroboros import ui_translation as gen
from ouroboros.contracts.skill_manifest import parse_skill_manifest_text
from tests.group_run import run_in_group

SAMPLE = json.loads((pathlib.Path(__file__).parent / "fixtures" / "ui_dictionary_7_14_8.json").read_text(encoding="utf-8"))
STRANGERS = {"alice@private.test", "Use alice@private.test in rotation", "alice{n}@private.test", "openai/gpt-quill",
             "Fix the calendar of Alice Quill", "code:Sleeping until 14:05 (UTC+03:00).", "code:Wake-up 7f3a9c1e22b4 is running."}
LABELS = {"Settings", "Out of rotation", "{n} pending", "Built in · Official", "New task in {name}", "code:task.headline.done",
          "code:places.account.you"}
OF_THE_OWNER = {"Alice Quill", "Save", "Slack of Bob Reed"}  # two edits (one over an import) and an imported line


@pytest.fixture(scope="module")
def ours():
    return cleanup.own_words()


@pytest.fixture
def old(tmp_path):
    path = memory.memory_path(tmp_path, "ru")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(SAMPLE["dictionary"], ensure_ascii=False), encoding="utf-8")
    memory.pending_path(tmp_path, "ru").write_text(json.dumps(SAMPLE["queue"], ensure_ascii=False), encoding="utf-8")
    return tmp_path


def test_an_entry_stays_when_the_program_itself_says_every_piece_of_it(ours):
    for label in ("Settings", "Out of rotation", "{n1} of {n2} in rotation", "New task in {name}", "Built in · Official",
                  "Consciousness per 24 hours", "Consciousness per {n} hours", "code:MyApp.Title", "code:task.headline.done",
                  "Messages, posts, skills, connectors and starting work are read first. Saved in Settings."):  # two sentences the page joins
        assert ours(label, {}), label
    for stranger in (*STRANGERS, "$38 of $200", "58% used · resets in 1d", "Alice", "Ian", "Work laptop of Alice", "Alice Quill · Official", "code:Private Alice",
                     "Next up: alice{n}", "code:Alice", "code:alice@private.test", "14:05", "Main <alice@private.test>", "Settings {alice@private.test}",
                     "Settings · 14:35", "Active · $34.50", "$15", "$500", "$1,200", "2026-12-20", "{alice}",
                     "Settings. Alice"):
        assert not ours(stranger, {}), stranger
    # What a bundled skill says it is for, also where its manifest writes that in quotes.
    for skill in ("consilium", "telegram"):
        manifest = parse_skill_manifest_text((cleanup._REPO / "skills" / skill / "SKILL.md").read_text(encoding="utf-8"))
        assert ours(manifest.description, {}), skill
    # A name that spells a word of the interface cannot be told from it, and says no more than the interface does.
    assert ours("Main", {}) and ours("Fix the calendar", {"context": memory.HOST_TEMPLATE_CONTEXT})


# Every phrase the page hands to its translator, in each of its wordings, as a parser of the language reads it.
_PHRASES = r"""
import { readdirSync, readFileSync } from 'node:fs';
import * as acorn from './tests/vendor/acorn.mjs';
const PHRASE = { tx: 0, fmt: 0, say: 0, sentence: 0, tr: 1, fmtInto: 1 }, found = new Set();
const sums = (heads, tails) => heads.flatMap((head) => tails.map((tail) => head + tail));
function wordings(node) {
    if (node.type === 'TemplateLiteral') return node.quasis.reduce((all, { value }, i) => sums(i ? sums(all, wordings(node.expressions[i - 1])) : all, [value.cooked]), ['']);
    if (node.type === 'BinaryExpression' && node.operator === '+') return sums(wordings(node.left), wordings(node.right));
    if (node.type === 'ConditionalExpression') return [...wordings(node.consequent), ...wordings(node.alternate)];
    if (node.type === 'LogicalExpression') return [...wordings(node.left), ...wordings(node.right)];
    return [typeof node.value === 'string' ? node.value : '{}'];
}
function visit(node) {
    const argument = node.type === 'CallExpression' && node.arguments[PHRASE[(node.callee.property || node.callee).name]];
    if (argument) for (const phrase of wordings(argument)) found.add(phrase);
    for (const child of Object.values(node).flat()) if (child?.type) visit(child);
}
for (const name of ['app.js', ...readdirSync('modules', { recursive: true }).filter((name) => name.endsWith('.js')).map((name) => `modules/${name}`)]) {
    visit(acorn.parse(readFileSync(name, 'utf8'), { ecmaVersion: 'latest', sourceType: 'module' }));
}
console.log(JSON.stringify([...found]));
"""


def _wordings(node):
    if isinstance(node, ast.JoinedStr):
        return ["".join(one) for one in itertools.product(*map(_wordings, node.values))]
    if isinstance(node, ast.FormattedValue):
        return _wordings(node.value)
    if isinstance(node, ast.IfExp):
        return [*_wordings(node.body), *_wordings(node.orelse)]
    return [node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else "{}"]


def test_no_phrase_of_the_page_or_the_host_is_taken_for_a_persons_word(ours):
    """The whole list, not examples: a phrase lost here turns English again on every install and is bought once more."""
    node = shutil.which("node")
    assert node, "Node is required: the page's modules are read by a parser of their language"
    run = run_in_group([node, "--input-type=module", "-e", _PHRASES], cwd=cleanup._REPO / "web", timeout=100)
    assert run.returncode == 0, run.stdout + run.stderr
    phrases = [phrase for phrase in json.loads(run.stdout) if re.search("[A-Za-z]{2}", re.sub(r"\{\w*\}", "", phrase))]
    assert len(phrases) > 3_000 and [phrase for phrase in phrases if not ours(memory.key_text(phrase), {})] == []
    sentences = set()
    for path in ("ouroboros/consciousness_view.py", "supervisor/queue.py", *sorted((cleanup._REPO / "ouroboros" / "gateway").glob("*.py"))):
        nodes = list(ast.walk(ast.parse((cleanup._REPO / path).read_text(encoding="utf-8"))))
        inside = {id(part) for node in nodes if isinstance(node, (ast.JoinedStr, ast.Expr)) for part in ast.walk(node) if part is not node}
        for node in nodes:
            if id(node) not in inside and isinstance(node, (ast.Constant, ast.JoinedStr)):
                sentences.update(_wordings(node))
    # Two words at least; a text that itself writes braces describes a request to a developer and is never a label.
    sentences = {text for text in sentences if re.search("[a-z]{2} [a-z]{2}", text) and "{" not in re.sub(r"\{\w*\}", "", text)}
    assert len(sentences) > 1_500 and [text for text in sentences if not ours(memory.key_text(text), {})] == []


def test_the_cleaning_takes_the_strangers_once_and_leaves_the_owners_and_imported_words(old, ours, monkeypatch):
    monkeypatch.setattr(cleanup, "own_words", lambda: ours)
    before = memory.load_memory(old, "ru")
    told = []
    cleanup.run(old, lambda tag, revision: told.append((tag, revision)))
    doc = memory.load_memory(old, "ru")
    assert set(doc["entries"]) == {key for key in before["entries"] if key not in STRANGERS and key != "$38 of $200"} >= LABELS | OF_THE_OWNER
    assert all(doc["entries"][key] == before["entries"][key] for key in doc["entries"]) and doc["shadow"] == before["shadow"]
    assert doc["refused"] == {} and doc["cleaned"]["removed"] == len(before["entries"]) - len(doc["entries"]) + len(before["refused"])
    queue = json.loads(memory.pending_path(old, "ru").read_text(encoding="utf-8"))["items"]
    assert set(queue) == {"Close", "code:task.headline.warn"}, "nothing queued before is bought after"
    assert told == [("ru", doc["revision"])]
    # Once: what the fixed page asks for from now on is a label, whoever wrote the screen it stands on.
    memory.update_memory(old, "ru", lambda d: memory.apply_generated(d, {"Kanban of a hub skill": {"text": "Канбан"}}, model="m") and d)
    monkeypatch.setattr(cleanup, "own_words", lambda: pytest.fail("a cleaned dictionary reads no source file"))
    cleanup.run(old, lambda *_: pytest.fail("nothing left to clean"))
    assert "Kanban of a hub skill" in memory.load_memory(old, "ru")["entries"] and cleanup.waiting(old) == []


def test_a_dictionary_an_older_version_wrote_after_a_rollback_is_cleaned_again(old, ours, monkeypatch):
    monkeypatch.setattr(cleanup, "own_words", lambda: ours)
    cleanup.run(old, lambda *_: None)
    path = memory.memory_path(old, "ru")
    # What 7.14.8 does with a header field it does not know: keeps it, and moves the revision with its own entry.
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["entries"]["alice@private.test"] = SAMPLE["dictionary"]["entries"]["alice@private.test"]
    path.write_text(json.dumps({**doc, "revision": doc["revision"] + 1}, ensure_ascii=False), encoding="utf-8")
    # Back on this version an edit before the cleaning does not settle the file.
    memory.update_memory(old, "ru", lambda d: {**d, "glossary_hash": "x"})
    assert cleanup.waiting(old) == ["ru"]
    cleanup.run(old, lambda *_: None)
    doc = memory.load_memory(old, "ru")
    assert "alice@private.test" not in doc["entries"] and doc["cleaned"]["removed"] == 1 and cleanup.waiting(old) == []
    # An older version that added a label alone leaves nothing to take out: the last date and count still stand beside Export.
    path.write_text(json.dumps({**doc, "revision": doc["revision"] + 1}, ensure_ascii=False), encoding="utf-8")
    cleanup.run(old, lambda *_: None)
    again = memory.load_memory(old, "ru")["cleaned"]
    assert cleanup.waiting(old) == [] and (again["at"], again["removed"]) == (doc["cleaned"]["at"], 1)


def test_a_new_dictionary_needs_no_cleaning_and_a_broken_one_is_left_as_it_is(tmp_path, monkeypatch):
    memory.update_memory(tmp_path, "de", lambda doc: doc, create=True)
    broken = memory.memory_path(tmp_path, "fr")
    broken.write_text("{", encoding="utf-8")
    assert cleanup.waiting(tmp_path) == []
    monkeypatch.setattr(cleanup, "own_words", lambda: pytest.fail("nothing to clean"))
    cleanup.run(tmp_path, lambda *_: None)
    assert broken.read_text(encoding="utf-8") == "{"


def test_a_damaged_queue_stops_neither_the_cleaning_nor_the_generator(old, ours, monkeypatch):
    monkeypatch.setattr(cleanup, "own_words", lambda: ours)
    for items in (["Close"], {"Close": "x", "carol@private.test": {"context": {}}}):
        path = memory.memory_path(old, "ru")
        path.write_text(json.dumps(SAMPLE["dictionary"], ensure_ascii=False), encoding="utf-8")
        memory.pending_path(old, "ru").write_text(json.dumps({**SAMPLE["queue"], "items": items}), encoding="utf-8")
        cleanup.run(old, lambda *_: None)
        assert not STRANGERS & set(memory.load_memory(old, "ru")["entries"]) and cleanup.waiting(old) == []


def test_what_an_older_version_queued_after_a_rollback_is_judged_before_it_is_bought(old, ours, monkeypatch):
    """Its queue moves without its dictionary while no model answers: back on this version only labels are bought."""
    monkeypatch.setattr(cleanup, "own_words", lambda: ours)
    cleanup.run(old, lambda *_: None)
    memory.record_missing(old, "ru", [{"key": "Kanban of a hub skill"}])
    assert cleanup.waiting(old) == [], "what this version queues is a label, whoever wrote the screen it stands on"
    path = memory.pending_path(old, "ru")
    queue = json.loads(path.read_text(encoding="utf-8"))
    row = SAMPLE["queue"]["items"]["Close"]
    path.write_text(json.dumps({**queue, "items": {**queue["items"], "carol@private.test": row, "Cancel": {**row, "attempts": 1}}}), encoding="utf-8")
    assert cleanup.waiting(old) == ["ru"]
    cleanup.run(old, lambda *_: pytest.fail("the dictionary itself did not change"))
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    assert set(items) == {"Close", "code:task.headline.warn", "Kanban of a hub skill", "Cancel"} and items["Cancel"]["attempts"] == 1
    assert cleanup.waiting(old) == []


def test_an_older_queue_is_judged_also_when_its_dictionary_is_gone_or_damaged(old, ours, monkeypatch):
    monkeypatch.setattr(cleanup, "own_words", lambda: ours)
    path, queue = memory.memory_path(old, "ru"), memory.pending_path(old, "ru")
    for dictionary in (None, "{"):
        path.unlink() if dictionary is None else path.write_text(dictionary, encoding="utf-8")
        queue.write_text(json.dumps(SAMPLE["queue"]), encoding="utf-8")
        assert cleanup.waiting(old) == ["ru"]
        cleanup.run(old, lambda *_: pytest.fail("there is no dictionary to change"))
        assert set(json.loads(queue.read_text(encoding="utf-8"))["items"]) == {"Close", "code:task.headline.warn"}
        assert cleanup.waiting(old) == [] and (path.read_text(encoding="utf-8") if path.exists() else None) == dictionary


def test_an_english_interface_cleans_the_dictionary_of_a_language_used_before(old, ours, monkeypatch):
    monkeypatch.setattr(cleanup, "own_words", lambda: ours)
    monkeypatch.setattr(gen, "_WORKER", gen._Worker())
    monkeypatch.setattr(gen, "_broadcast", lambda message: True)
    monkeypatch.setattr(memory, "current_language", lambda **_k: "")
    gen.start_background(old)
    gen._WORKER.thread.join(timeout=30)
    assert not STRANGERS & set(memory.load_memory(old, "ru")["entries"])


def test_the_generator_cleans_before_it_buys_a_queue_made_before(old, ours, monkeypatch):
    """Also a dictionary of a language nobody uses now: its export would hand the names out all the same."""
    from tests.test_ui_translation import FakeLight

    monkeypatch.setattr(cleanup, "own_words", lambda: ours)
    monkeypatch.setattr(gen, "_WORKER", gen._Worker())
    monkeypatch.setattr(gen, "_IN_FLIGHT", {})
    monkeypatch.setattr(gen, "_light_route", lambda: ("fake/light", False, True))
    monkeypatch.setattr(gen, "_broadcast", lambda message: True)
    monkeypatch.setattr(gen, "enqueue_catalog", lambda *_a, **_k: 0)
    monkeypatch.setattr(memory, "current_language", lambda **_k: "ru")
    memory.memory_path(old, "de").write_text(json.dumps({**SAMPLE["dictionary"], "language": "de"}, ensure_ascii=False), encoding="utf-8")
    client = FakeLight([(json.dumps({"translations": [{"id": 0, "text": "Закрыть"}, {"id": 1, "text": "Готово с оговорками"}]}), "stop")])
    gen.set_client_factory(lambda: client)
    gen.start_background(old)
    gen._WORKER.thread.join(timeout=30)
    asked = json.dumps(client.calls[0], ensure_ascii=False, default=str)
    assert "Close" in asked and "carol@private.test" not in asked and "15:20" not in asked and len(client.calls) == 1
    for tag in ("ru", "de"):
        assert not STRANGERS & set(memory.load_memory(old, tag)["entries"]), tag


def test_an_export_hands_out_no_stranger_even_before_the_cleaning_and_writes_nothing(old, ours, monkeypatch):
    from tests.test_ui_i18n_api import _client

    monkeypatch.setattr(cleanup, "own_words", lambda: ours)
    path = memory.memory_path(old, "ru")
    was = path.read_bytes()
    with _client(old) as client:
        pack = client.get("/api/ui/i18n/export?language=ru").json()
        assert path.read_bytes() == was
        assert set(pack["entries"]) >= LABELS | OF_THE_OWNER and not STRANGERS & set(pack["entries"]) and "refused" not in pack
        assert client.post("/api/ui/i18n/import", json={**pack, "language": "uk"}).status_code == 200, "the pack still imports"


def test_nothing_is_judged_when_the_programs_own_files_cannot_be_read(old, monkeypatch):
    from tests.test_ui_i18n_api import _client

    monkeypatch.setattr(cleanup, "_REPO", old / "nowhere")
    was = memory.memory_path(old, "ru").read_bytes()
    cleanup.run(old, lambda *_: pytest.fail("nothing was cleaned"))
    assert memory.memory_path(old, "ru").read_bytes() == was and cleanup.waiting(old) == ["ru"], "the next run tries again"
    assert memory.pending_count(old, "ru") == 0, "a queue nobody can judge is let go, never bought"
    with _client(old) as client:
        refused = client.get("/api/ui/i18n/export?language=ru")
        assert refused.status_code == 503 and refused.json()["code"] == "memory_busy"


def test_the_queue_takes_a_code_and_never_a_sentence_used_as_one(tmp_path):
    codes = [{"key": key, "context": {}} for key in gen.catalog_entries()]
    assert memory.record_missing(tmp_path, "ru", codes)["dropped"] == 0, "every host code names a row"
    assert memory.record_missing(tmp_path, "de", [{"key": "code:MyApp.Title"}, {"key": "code:Sleeping until 14:05."}]) == {
        "accepted": 1, "dropped": 1, "pending": 1}
