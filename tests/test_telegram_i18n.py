"""The Telegram bridge speaks the install's interface language (skills/telegram/lib/telegram_i18n.py):
English source tables read through the translation memory, host sentences relayed with a
miss, the /language keyboard and command going through the host's one language writer, and
the one-time migration of the retired bridge-private TELEGRAM_LANGUAGE."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from ouroboros import i18n_memory as memory

_ROOT = Path(__file__).resolve().parents[1] / "skills" / "telegram"


def _load_plugin():
    pkg = types.ModuleType("tg_i18n_test")
    pkg.__path__ = [str(_ROOT)]
    sys.modules["tg_i18n_test"] = pkg
    spec = importlib.util.spec_from_file_location("tg_i18n_test.plugin", _ROOT / "plugin.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Api:
    def __init__(self, state_dir: Path):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.logs = []

    def get_state_dir(self):
        return str(self.state_dir)

    def get_settings(self, keys):
        return {"TELEGRAM_BOT_TOKEN": "token"}

    def get_skill_token(self):
        return types.SimpleNamespace(use_in_request=lambda: "skill-token")

    def log(self, level, message, **fields):
        self.logs.append((level, message))


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    module = _load_plugin()
    root = tmp_path / "data"
    module.telegram_i18n.configure(root)
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "")
    yield module
    module.telegram_i18n.configure(None)


def _seed(root: Path, tag: str, entries: dict, label: str = "") -> None:
    memory.update_memory(root, tag, lambda doc: (memory.apply_generated(doc, entries, model="test"), doc)[1],
                         create=True, profile={"label": label} if label else None)


def test_tables_read_english_without_a_language_and_the_memory_with_one(plugin, tmp_path, monkeypatch):
    i18n = plugin.telegram_i18n
    menu = plugin._LOCALIZED_TEXTS
    assert i18n.language() == ""
    assert menu[""]["btn_back"] == "⬅️ Back to main panel"
    assert menu["en"]["btn_back"] == "⬅️ Back to main panel"
    assert "lang_en" not in menu.en and "lang_ru" not in menu.en, "no language is enumerated in the table"

    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _seed(tmp_path / "data", "ru", {
        "code:tg.menu.btn_back": {"text": "⬅️ Назад в меню"},
        "code:tg.menu.lang_changed": {"text": "✅ Язык интерфейса: {language}"},
    }, label="Русский")
    texts = menu[i18n.language()]
    assert texts["btn_back"] == "⬅️ Назад в меню"
    assert texts["lang_changed"].format(language="Русский") == "✅ Язык интерфейса: Русский"
    assert texts["btn_metrics"] == "📉 Status & Metrics", "a row the memory lacks stays English"
    assert texts.get("no_such_key", "fallback") == "fallback"
    assert i18n.label("ru") == "Русский" and i18n.label("") == "English" and i18n.label("qya") == "qya"
    assert [row["language"] for row in i18n.known_languages()] == ["ru"]


def test_every_bridge_table_is_registered_with_the_generator(plugin):
    from ouroboros import ui_translation

    entries = ui_translation.catalog_entries()
    for table, key, english in (
        ("menu", "btn_back", "⬅️ Back to main panel"),
        ("quiz", "hint", "Tap an option, or reply to this message with your own answer."),
        ("inbound", "unsupported", None),
        ("health", "queue", "Queue"),
        ("subagent", "scheduled", "queued"),
        ("notify", "task_finished", "{icon} Task {id} {word}{tail}"),
    ):
        item = entries[f"code:tg.{table}.{key}"]
        if english is not None:
            assert item["text"] == english
        assert item["context"]["table"] == f"tg.{table}"
    # Words only a panel asks for, and the window's reason codes (two of them stand for several sentences), are in no
    # table: registering them would start a batch nobody asked for.
    assert not {"code:tg.menu.unavailable", "code:tg.health.running", "code:tg.health.pending",
                "code:work.because.project_admission", "code:work.because.peer_answer"} & set(entries)
    assert not [key for key in entries if key.startswith("code:work.")]


def test_relayed_host_sentences_are_sent_as_the_host_wrote_them_and_are_never_translation_keys(plugin, tmp_path, monkeypatch):
    """A question's host facts and a task's reason line carry ids, times, the English task-control
    words and sometimes the author's own rationale. The bridge relays them unchanged: translating
    the flattened sentence would translate a control word or authored prose, and make every
    question a unique key."""
    import sys

    i18n = plugin.telegram_i18n
    assert not hasattr(i18n, "phrase"), "no whole-sentence relay translation seam"
    root = tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _seed(root, "ru", {"Asked by task 3f2a9c8e, 12:00; seen 3 min ago.": {"text": "ПЕРЕВОД"}})
    quiz = sys.modules["tg_i18n_test.lib.telegram_quiz"]
    facts = "Asked by task 3f2a9c8e, 12:00; seen 3 min ago."
    body = quiz.render_quiz_text("Ship it?", ["Yes", "No"], "", "", host_facts=facts, lang="ru")
    assert facts in body and "ПЕРЕВОД" not in body
    assert memory.pending_count(root, "ru") == 0 or facts not in dict(memory.take_pending(root, "ru", 50))
    notifier = sys.modules[plugin.__package__ + ".lib.telegram_notifier"]
    reason = "Stop now / Wrap up: the author's own reason λ."
    _seed(root, "ru", {reason: {"text": "ПЕРЕВОД"}})
    text = notifier._completion_text({"outcome_phase": "warn", "reason_detail": reason}, "root", "ru")
    assert reason in text and "ПЕРЕВОД" not in text
    assert reason not in dict(memory.take_pending(root, "ru", 50))


def test_language_keyboard_lists_english_the_memories_on_disk_and_marks_the_current_one(plugin, tmp_path, monkeypatch):
    _seed(tmp_path / "data", "ru", {}, label="Русский")
    _seed(tmp_path / "data", "qya", {}, label="Quenya")
    header, rows = plugin._build_language_keyboard("")
    assert "Currently active: **English**" in header and "/language <name>" in header
    assert [row[0]["callback_data"] for row in rows] == ["set_lang:en", "set_lang:qya", "set_lang:ru", "nav:menu"]
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    header, rows = plugin._build_language_keyboard("ru")
    assert "Currently active: **Русский**" in header
    assert [row[0]["text"] for row in rows][:3] == ["🇬🇧 English (source)", "Quenya", "• Русский"]
    assert all(len(row[0]["callback_data"].encode()) <= 64 for row in rows)


def test_bot_commands_are_english_source_read_through_the_table(plugin, tmp_path, monkeypatch):
    commands = plugin._bot_commands(plugin._COMMAND_MODE_FULL, "")
    assert commands[0] == {"command": "menu", "description": "Interactive panel"}
    assert {c["command"] for c in commands} >= {"menu", "language", "status", "help", "evolve", "panic"}
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _seed(tmp_path / "data", "ru", {"code:tg.menu.cmd_menu": {"text": "Панель управления"}})
    assert plugin._bot_commands(plugin._COMMAND_MODE_STRICT, "ru")[0]["description"] == "Панель управления"


def test_choose_language_relays_to_the_host_writer_and_reports_each_outcome(plugin, tmp_path, monkeypatch):
    api = Api(tmp_path / "state")
    posts, said = [], []

    async def fake_post(_api, path, payload):
        posts.append((path, payload))
        return posts_answer[0]

    async def notify(text):
        said.append(text)

    monkeypatch.setattr(plugin, "_host_post", fake_post)
    _seed(tmp_path / "data", "qya", {}, label="Quenya")
    posts_answer = [(200, {"ok": True, "language": "qya"})]
    assert asyncio.run(plugin._choose_language(api, "Quenya", "", notify)) == "qya"
    assert posts == [("/ui/language", {"language": "Quenya"})]
    assert said == ["✅ Interface language changed to Quenya"]

    posts_answer = [(400, {"ok": False, "code": "language_needs_model", "error": "no model"})]
    assert asyncio.run(plugin._choose_language(api, "Klingon", "", notify)) == ""
    assert said[-1].startswith("⚠️ A language name needs a model")

    posts_answer = [(502, {"ok": False, "code": "language_resolve_failed", "error": "the model could not be asked"})]
    assert asyncio.run(plugin._choose_language(api, "Klingon", "", notify)) == ""
    assert said[-1] == "⚠️ The language could not be changed: the model could not be asked"

    async def broken(_api, path, payload):
        raise ConnectionError("host down")

    monkeypatch.setattr(plugin, "_host_post", broken)
    assert asyncio.run(plugin._choose_language(api, "ru", "", notify)) == ""
    assert said[-1] == "⚠️ The language could not be changed: ConnectionError"


def test_migration_moves_the_retired_bridge_language_to_the_install_once(plugin, tmp_path, monkeypatch):
    api = Api(tmp_path / "state")
    settings_path = api.state_dir / "settings.json"
    posts = []

    async def fake_post(_api, path, payload):
        posts.append((path, payload))
        return 200, {"ok": True, "language": payload["language"]}

    monkeypatch.setattr(plugin, "_host_post", fake_post)
    i18n = plugin.telegram_i18n
    # Nothing to migrate: no legacy value, or English, or the install already chose.
    assert i18n.migration_target({}) is None
    assert i18n.migration_target({"TELEGRAM_LANGUAGE": "en"}) is None
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "de")
    assert i18n.migration_target({"TELEGRAM_LANGUAGE": "ru"}) is None
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "")
    assert i18n.migration_target({"TELEGRAM_LANGUAGE": "ru"}) == "ru"
    assert i18n.migration_target({"TELEGRAM_LANGUAGE": "ru", "TELEGRAM_LANGUAGE_MIGRATED": "ru"}) is None

    settings_path.write_text(json.dumps({"TELEGRAM_CHAT_ID": "42", "TELEGRAM_LANGUAGE": "ru"}), encoding="utf-8")
    lang = asyncio.run(plugin._migrate_bridge_language(api, json.loads(settings_path.read_text(encoding="utf-8")), ""))
    assert lang == "ru" and posts == [("/ui/language", {"language": "ru"})]
    stored = json.loads(settings_path.read_text(encoding="utf-8"))
    assert stored["TELEGRAM_LANGUAGE_MIGRATED"] == "ru"
    # The second start does nothing.
    assert asyncio.run(plugin._migrate_bridge_language(api, stored, "")) == "" and len(posts) == 1
    # A host refusal is recorded once, never retried on every start.
    settings_path.write_text(json.dumps({"TELEGRAM_LANGUAGE": "ru"}), encoding="utf-8")

    async def refusing(_api, path, payload):
        posts.append((path, payload))
        return 400, {"ok": False, "code": "language_not_a_tag"}

    monkeypatch.setattr(plugin, "_host_post", refusing)
    assert asyncio.run(plugin._migrate_bridge_language(api, {"TELEGRAM_LANGUAGE": "ru"}, "")) == ""
    assert json.loads(settings_path.read_text(encoding="utf-8"))["TELEGRAM_LANGUAGE_MIGRATED"] == "refused:language_not_a_tag"
    # A dead host defers: nothing recorded, so the next start retries.
    settings_path.write_text(json.dumps({"TELEGRAM_LANGUAGE": "ru"}), encoding="utf-8")

    async def dead(_api, path, payload):
        raise ConnectionError("host down")

    monkeypatch.setattr(plugin, "_host_post", dead)
    assert asyncio.run(plugin._migrate_bridge_language(api, {"TELEGRAM_LANGUAGE": "ru"}, "")) == ""
    assert "TELEGRAM_LANGUAGE_MIGRATED" not in json.loads(settings_path.read_text(encoding="utf-8"))


def test_settings_form_no_longer_offers_a_bridge_language(plugin, tmp_path):
    api = Api(tmp_path / "state")
    captured = {}
    api.register_supervised_task = lambda *args, **kwargs: None
    api.subscribe_event = lambda *args, **kwargs: None
    api.register_route = lambda *args, **kwargs: None
    api.register_settings_section = lambda name, **kwargs: captured.update(kwargs)
    plugin.register_miniapp = lambda _api: None
    plugin.register(api)
    fields = [field["name"] for component in captured["schema"]["components"] if component.get("type") == "form"
              for field in component["fields"]]
    assert "TELEGRAM_LANGUAGE" not in fields and "TELEGRAM_COMMAND_MODE" in fields
    from tg_i18n_test.scripts.telegram_settings import _SETTINGS_FORM_KEYS

    assert "TELEGRAM_LANGUAGE" not in _SETTINGS_FORM_KEYS
    assert plugin.telegram_i18n.drive_root() == plugin._data_dir(api)


def test_a_row_the_memory_lacks_is_reported_once_and_wakes_the_generator(plugin, tmp_path, monkeypatch):
    i18n = plugin.telegram_i18n
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _seed(tmp_path / "data", "ru", {"code:tg.menu.btn_back": {"text": "⬅️ Назад"}})
    woken = []
    monkeypatch.setattr(i18n, "_wake_generator", lambda r, tag: woken.append(tag))
    monkeypatch.setattr(i18n, "_REPORTED", {})
    texts = plugin._LOCALIZED_TEXTS["ru"]
    assert texts["btn_back"] == "⬅️ Назад" and woken == []
    assert texts["btn_metrics"] == "📉 Status & Metrics"
    assert texts["btn_metrics"] == "📉 Status & Metrics"
    assert woken == ["ru"], "one wake for the first miss, none for the repeat"
    pending = dict(memory.take_pending(tmp_path / "data", "ru", 10))
    assert pending["code:tg.menu.btn_metrics"]["context"] == {"source": "📉 Status & Metrics", "table": "tg.menu", "role": "telegram"}


def test_a_panels_missing_rows_are_asked_for_together_once_drawn_and_wake_nothing_else(plugin, tmp_path, monkeypatch):
    from ouroboros import ui_translation as gen

    worker = gen._Worker()
    worker.thread = types.SimpleNamespace(is_alive=lambda: True)  # scheduled, never run here
    monkeypatch.setattr(gen, "_WORKER", worker)
    i18n, root = plugin.telegram_i18n, tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _seed(root, "ru", {})
    woken = []
    monkeypatch.setattr(i18n, "_wake_generator", lambda r, tag: woken.append(tag))
    monkeypatch.setattr(i18n, "_REPORTED", {})
    texts = plugin._LOCALIZED_TEXTS["ru"]

    async def draw(fail=False):
        async with i18n.panel_draw("ru"):
            await asyncio.to_thread(lambda: (texts["btn_back"], texts["btn_back"]))  # a panel is built in a thread
            assert memory.pending_count(root, "ru") == 0
            if fail:
                raise RuntimeError("the panel was not sent")

    with pytest.raises(RuntimeError):
        asyncio.run(draw(fail=True))
    assert memory.pending_count(root, "ru") == 0 and not worker.wake.is_set()
    asyncio.run(draw())
    assert list(worker.asked["ru"]) == ["code:tg.menu.btn_back"] and not worker.due
    assert woken == [] and memory.pending_count(root, "ru") == 1
    assert texts["btn_back"] and woken == ["ru"], "outside a panel a missing row starts the generator as before"


def test_a_row_someone_emptied_is_empty_on_a_panel_and_a_button_keeps_its_words(plugin, tmp_path, monkeypatch):
    i18n, root = plugin.telegram_i18n, tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    memory.update_memory(root, "ru", lambda doc: (memory.apply_import(doc, {"entries": {
        "code:tg.menu.tasks_title": {"text": ""}, "code:tg.menu.btn_back": {"text": ""},
        "code:tg.menu.metrics_title": {"text": ""}}}), doc)[1], create=True)
    asked = []
    monkeypatch.setattr(i18n, "request_words", lambda tag, misses: asked.append(misses))
    texts = plugin._LOCALIZED_TEXTS["ru"]

    async def draw():
        async with i18n.panel_draw("ru"):
            return texts["tasks_title"], texts["btn_back"], texts.format("metrics_title", info_text="12 works")

    title, button, metrics = asyncio.run(draw())
    assert title == "" and button == "⬅️ Back to main panel" and "12 works" in metrics and asked == []
    assert texts["tasks_title"] == "📋 Tasks", "a line sent by itself is never an empty message"


def test_format_falls_back_to_the_english_row_when_a_generated_template_does_not_fit(plugin, tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _seed(tmp_path / "data", "ru", {"code:tg.menu.lang_changed": {"text": "✅ Язык: {langauge}"}})  # a mangled placeholder
    texts = plugin._LOCALIZED_TEXTS["ru"]
    assert texts.format("lang_changed", language="Русский") == "✅ Interface language changed to Русский"
    _seed(tmp_path / "data", "ru", {"code:tg.menu.lang_changed": {"text": "✅ Язык: {language}"}})
    assert plugin._LOCALIZED_TEXTS["ru"].format("lang_changed", language="Русский") == "✅ Язык: Русский"


def test_format_fills_the_fields_str_format_reads_so_an_escaped_slot_never_drops_the_value(plugin, tmp_path, monkeypatch):
    """New imports reject escaped slots. An older dictionary can still contain one, so the bridge
    must keep the value in its English fallback for both text and plural forms."""
    root, english = tmp_path / "data", "📊 **Ouroboros live metrics**\n\n{info_text}\n---"
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "fr")

    def pin(entry):
        memory.update_memory(root, "fr", lambda doc: (memory.apply_import(doc, {"entries": {
            "code:tg.menu.metrics_title": {**entry, "source": english}}}), doc)[1], create=True)
        return plugin._LOCALIZED_TEXTS["fr"]

    for escaped in ({"text": "📊 État\n\n{{info_text}}\n---"}, {"forms": {"other": "📊 État\n\n{{info_text}}\n---"}}):
        with pytest.raises(memory.MemoryFormatError, match="interpolation slots"):
            pin(escaped)
        key = "code:tg.menu.metrics_title"
        entry = {**escaped, "source": english, "provenance": "imported"}
        memory.update_memory(root, "fr", lambda doc: {**doc, "entries": {key: entry}}, create=True)
        texts = plugin._LOCALIZED_TEXTS["fr"]
        assert texts["metrics_title"] == "📊 État\n\n{{info_text}}\n---"
        assert texts.format("metrics_title", info_text="12 works") == english.format(info_text="12 works")
    texts = pin({"text": "📊 État\n\n{info_text}\n---"})
    assert texts.format("metrics_title", info_text="12 works") == "📊 État\n\n12 works\n---"
    assert texts.format("metrics_title", info_text="{info_text} {0} {{x}}") == "📊 État\n\n{info_text} {0} {{x}}\n---"


def test_proactive_pushes_read_the_install_language_not_the_retired_bridge_key(plugin, monkeypatch):
    import sys

    notifier = sys.modules["tg_i18n_test.lib.telegram_notifier"]
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "de")
    assert notifier._notifier_language() == "de"
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "")
    assert notifier._notifier_language() == ""
    source = (Path(_ROOT / "lib" / "telegram_notifier.py")).read_text(encoding="utf-8")
    assert 'settings.get("TELEGRAM_LANGUAGE")' not in source, "no second language authority in the bridge"


def test_format_falls_back_for_any_formatting_failure_of_a_translated_template(plugin, tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _seed(tmp_path / "data", "ru", {"code:tg.menu.lang_changed": {"text": "✅ Язык: {language.foo}"}})  # an attribute field no caller supplies
    assert plugin._LOCALIZED_TEXTS["ru"].format("lang_changed", language="Русский") == "✅ Interface language changed to Русский"


def test_a_text_keys_generated_words_are_read_only_while_they_translate_that_sentence(plugin, tmp_path, monkeypatch):
    """#3889/#3992: a window's template keyed by a sentence may have bought another English under it. ``say`` reads a
    generated entry of a text key only while it translates this sentence (its ``source``, else the key itself) and asks
    for the sentence again; a person's or an import's words hold whatever English they name."""
    i18n, root, behind = plugin.telegram_i18n, tmp_path / "data", "behind “{name}”"
    part = {"text": behind, "params": {"name": "“⁨Atlas⁩”"}}
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")

    def said(write):
        memory.update_memory(root, "ru", lambda doc: (write(doc), doc)[1], create=True)
        with i18n.held() as misses:
            return i18n.say(part, "ru"), {key: ask["source"] for key, ask in misses.items()}, i18n.standing(part, "ru")

    window = "queued after {name}"
    assert said(lambda doc: memory.apply_generated(doc, {behind: {"text": "в очереди за {name}"}}, model="t",
                                                   sources={behind: window})) == (None, {behind: behind}, 0)
    assert said(lambda doc: memory.apply_generated(doc, {behind: {"text": "после {name}"}}, model="t")) == (
        "после “⁨Atlas⁩”", {}, 1)
    pin = {behind: {"text": "за {name}", "source": window}}
    assert said(lambda doc: memory.apply_import(doc, {"entries": pin})) == ("за “⁨Atlas⁩”", {}, 2)
    # a store written before text keys kept their source: the hash names the English, else the key is taken as it
    for hashed, read in ((window, (None, {behind: behind}, 0)), (behind, ("после “⁨Atlas⁩”", {}, 1)),
                         (None, ("после “⁨Atlas⁩”", {}, 1))):
        older = {behind: {"text": "после {name}", "provenance": "generated",
                          **({"source_hash": memory.source_hash(hashed)} if hashed else {})}}
        assert said(lambda doc: (memory.regenerate_reset(doc), doc["entries"].update(older))) == read, hashed


def test_draft_says_what_the_memory_has_and_where_each_english_piece_starts(plugin, tmp_path, monkeypatch):
    """A cut Tasks line may say a reason as far as the memory has it. ``draft`` says each missing part in its English
    and names where that part's own wording starts in the sentence as the translation lays it out: a moved slot moves
    it, a value's length moves what follows, a part whose own text is whitespace and filled slots shows none
    (``None``). ``say`` is that sentence only when nothing is missing; both report the same misses."""
    i18n, root = plugin.telegram_i18n, tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    mail = {"text": "a message arrives", "code": "work.sleep.mail"}
    task = {"text": "“{name}” finishes", "params": {"name": "Atlas 🌙"}}
    sleep = {"text": "Sleeping until {what}", "params": {"what": {"text": "{a} {b}", "params": {"a": task, "b": mail}}}}

    def drafted(entries):
        _seed(root, "ru", entries)
        with i18n.held() as said:
            spoken = i18n.say(sleep, "ru")
        with i18n.held() as drew:
            text, holes = i18n.draft(sleep, "ru")
        assert set(said) == set(drew)
        return text, holes, spoken, set(drew)

    text, holes, spoken, asked = drafted({"Sleeping until {what}": {"text": "Спит до: {what}"},
                                          "“{name}” finishes": {"text": "завершится «{name}»"}})
    assert text == "Спит до: завершится «Atlas 🌙» a message arrives" and holes == [text.index("a message"), None]
    assert spoken is None and asked == {"code:work.sleep.mail", "{a} {b}"}
    text, holes, _, _ = drafted({"Sleeping until {what}": {"text": "{what} — спит"}})
    assert text == "завершится «Atlas 🌙» a message arrives — спит" and holes == [text.index("a message"), None]
    text, holes, spoken, asked = drafted({"Sleeping until {what}": {"text": "Спит до: {what}"},
                                          "“{name}” finishes": {"text": "{name} завершит работу и ещё долго"}})
    assert holes == [text.index("a message"), None] and text.startswith("Спит до: Atlas")
    text, holes, spoken, asked = drafted({"code:work.sleep.mail": {"text": "придёт письмо"},
                                          "{a} {b}": {"text": "{a}, {b}"}})
    assert text == "Спит до: Atlas 🌙 завершит работу и ещё долго, придёт письмо"
    assert (holes, spoken, asked) == ([], text, set())
    assert i18n.draft("plain", "ru") == ("plain", []) and i18n.draft({"text": "{x} y"}, "ru")[1] == [0]


def test_unseen_names_the_parts_whose_own_words_a_cut_hides_whole(plugin):
    """Offsets of the English ``say`` shows: a part stands where its own first character is (a slot's value is not its
    own), a shared code asks by its text, and nothing is hidden when the kept start is not that sentence's."""
    unseen, mail = plugin.telegram_i18n.unseen, {"text": "a message arrives", "code": "work.sleep.mail"}
    task = {"text": "“{name}” finishes", "params": {"name": "Atlas"}}
    either = {"text": "{a} or {b}", "params": {"a": task, "b": mail}}
    sleep = {"text": "Sleeping until {what}", "params": {"what": either}}
    english = "Sleeping until “Atlas” finishes or a message arrives"
    hidden = {"{a} or {b}", "“{name}” finishes", "code:work.sleep.mail"}
    cases = ((15, hidden), (16, hidden - {"“{name}” finishes"}), (32, hidden - {"“{name}” finishes"}),
             (33, {"code:work.sleep.mail"}), (36, set()), (len(english), set()))
    for kept, gone in cases:
        assert unseen(sleep, english[:kept]) == gone, kept
    assert unseen(sleep, "Sleeping until “Orion”") == set() and unseen({}, "") == set()
    shared = {"text": "Waiting for Project verification", "code": "work.because.project_admission", "shared": True}
    assert unseen(shared, "") == {shared["text"]} and unseen(shared, "W") == set()
