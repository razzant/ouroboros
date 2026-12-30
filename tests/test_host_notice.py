"""A host notice: one phrase, its next step and its details (DESIGN principle 7, ``ouroboros/host_notice.py``).

The producer writes the phrase as the row's text and the typed notice beside it; the row keeps the notice through
persistence and history; readers are sent one line, the phrase and its step in the install's language; the mind reads
the step and the raw details beside the phrase, so a raw error it read in an older row's words stays in its view.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import typing
from types import SimpleNamespace

import pytest

from ouroboros import host_notice
from ouroboros.dialogue_provenance import dialogue_text
from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.gateway.history_contracts import ChatHistoryMessage
from ouroboros.gateway.schema import validate_ingress
from supervisor import message_bus
from tests.test_telegram_i18n import _seed

RAW = "PhysicalAttemptPreparationFailed: StoreBusy: current store lock unavailable: /Users/x/packs_publication.lock"


def test_a_notice_carries_a_known_step_and_its_raw_details_and_refuses_words_nobody_wrote():
    assert host_notice.notice("task_exception", details=RAW) == {"code": "task_exception", "details": RAW}
    assert host_notice.notice("budget_exhausted", step="raise_total_budget", details="  ") == {
        "code": "budget_exhausted", "step": "raise_total_budget"}
    with pytest.raises(ValueError):
        host_notice.notice("x", step="press_the_magic_button")
    assert host_notice.stored({"notice": {"code": "c", "details": "d", "line": "the reader's line"}}) == {
        "code": "c", "details": "d"}, "a row persists no reader's line"
    assert host_notice.notice_of({"notice": {"details": "no code"}}) == {}


def test_the_raw_error_the_mind_read_in_an_older_row_stays_in_its_view():
    """BIBLE P1: the old row said the exception in its words; the notice row says a phrase, and the mind reads the
    same exception beside it (``dialogue_text``, the one reader of history, search and memory rows)."""
    old = {"direction": "system", "role": "system", "text": f"⚠️ Error during processing: {RAW}"}
    notice = {"direction": "system", "role": "system", "text": "This task stopped on an unexpected error.",
              **host_notice.fields("task_exception", details=RAW)}
    assert RAW in dialogue_text(old) and RAW in dialogue_text(notice)
    assert dialogue_text(notice) == f"This task stopped on an unexpected error.\n[Details: {RAW}]"
    stepped = {"text": "The total budget is spent, so this turn did not start.",
               **host_notice.fields("budget_exhausted", step="raise_total_budget")}
    assert dialogue_text(stepped).endswith(f"\n[Step: {host_notice.STEPS['raise_total_budget']}]")
    instructed = {
        "text": "The update was rolled back, and your saved local changes are still preserved.",
        **host_notice.fields("rollback_stash_kept", step="restore_kept_changes",
                             instruction="git stash apply rescue-local-1", details="conflict in app.py"),
    }
    assert "\n[Instruction: git stash apply rescue-local-1]\n[Details: conflict in app.py]" in dialogue_text(instructed)
    from ouroboros.memory import Memory

    assert RAW in Memory.summarize_progress(SimpleNamespace(), [{**notice, "ts": "2026-11-21T12:00:00Z"}])


def test_the_one_line_joins_the_phrase_and_its_step_each_translated_first(tmp_path, monkeypatch):
    phrase = "The total budget is spent, so this turn did not start."
    row = {"text": phrase, "role": "system", **host_notice.fields("budget_exhausted", step="raise_total_budget")}
    assert host_notice.notice_line(row, "") == f"{phrase} {host_notice.STEPS['raise_total_budget']}"
    _seed(tmp_path, "ru", {phrase: {"text": "Бюджет исчерпан."},
                           "code:notice.step.raise_total_budget": {"text": "Поднимите его."}})
    assert host_notice.notice_line(row, "ru", drive_root=tmp_path) == "Бюджет исчерпан. Поднимите его."
    # Its phrase alone is sent beside the line, in the same language (the call card sets the step under it).
    sent = host_notice.view(row, lang="ru", drive_root=tmp_path)["notice"]
    assert (sent["line"], sent["phrase"]) == ("Бюджет исчерпан. Поднимите его.", "Бюджет исчерпан.")
    # While the phrase has no translation the step stays English too: the line is in one language (RV4 17).
    _seed(tmp_path, "de", {"code:notice.step.raise_total_budget": {"text": "Erhöhen."}})
    assert host_notice.notice_line(row, "de", drive_root=tmp_path) == f"{phrase} {host_notice.STEPS['raise_total_budget']}"
    # The technical pause is translated by its text, as Telegram did before notices; other rows keep their words.
    pause = {"text": "Paused for its authority.", "role": "system", "system_type": "task_pause_notice",
             "pause_reason": "authority"}
    _seed(tmp_path, "ru", {pause["text"]: {"text": "Пауза."}, "Some host words.": {"text": "Нет."}})
    assert host_notice.notice_line(pause, "ru", drive_root=tmp_path) == "Пауза."
    assert host_notice.notice_line({**pause, "pause_reason": "owner"}, "ru", drive_root=tmp_path) == pause["text"]
    assert host_notice.notice_line({"text": "Some host words.", "role": "system"}, "ru", drive_root=tmp_path) == "Some host words."


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """The real bridge over a disposable data root; frames are what a socket would receive."""
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "progress.jsonl").touch()
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    events: list = []
    monkeypatch.setattr(message_bus, "publish_event", lambda _kind, event: events.append(event))
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7})
    bridge = message_bus.LocalChatBridge({})
    frames: list = []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    return SimpleNamespace(frames=frames, events=events, root=tmp_path)


def test_a_notice_row_keeps_its_notice_and_every_reader_is_sent_its_line(chat):
    phrase = "This turn stopped on an unexpected error."
    message_bus.send_with_budget(1, phrase, task_id="t1", role="system", system_type="task_error",
                                 progress_meta=host_notice.fields("task_exception", details=RAW))
    message_bus.send_with_budget(1, "No conversation carrier could start, so this turn continues inside the server "
                                    "process.", is_progress=True, task_id="t1", role="system", system_type="worker_failure",
                                 progress_meta=host_notice.fields("conversation_degraded_executor", details="boot"))
    live = [frame for frame in chat.frames if frame.get("notice")]
    assert [frame["notice"]["line"] for frame in live] == [phrase, live[1]["content"]]
    assert live[0]["notice"]["details"] == RAW and live[0]["content"] == phrase, "the raw error is not its words"
    assert [event["notice"]["line"] for event in chat.events if event.get("notice")] == [phrase, live[1]["content"]]
    response = asyncio.run(make_chat_history_endpoint(chat.root)(SimpleNamespace(query_params={})))
    rows = [row for row in json.loads(response.body.decode("utf-8"))["messages"] if row.get("notice")]
    assert [(row["text"], row["notice"]) for row in rows] == [(frame["content"], frame["notice"]) for frame in live]
    for row in rows:
        assert not validate_ingress(row, ChatHistoryMessage), validate_ingress(row, ChatHistoryMessage)
    assert "notice" in typing.get_type_hints(ChatHistoryMessage)


def test_the_persisted_row_keeps_the_notice_without_any_readers_line(tmp_path):
    from supervisor.message_ingress import _chat_record

    _root, record = _chat_record("system", 1, 7, "A phrase.", drive_root=tmp_path, message_meta={
        "notice": {"code": "c", "step": "restart", "details": "raw", "line": "A phrase. Restart Ouroboros to recover."}})
    assert record["notice"] == {"code": "c", "step": "restart", "details": "raw"}
    _root, plain = _chat_record("system", 1, 7, "A phrase.", drive_root=tmp_path, message_meta={})
    assert "notice" not in plain


def test_a_host_notice_terminal_says_its_phrase_while_the_record_keeps_the_error(tmp_path):
    """``agent._task_exception_terminal``'s notice reaches the row through the terminal seam; a published text the
    host joined other words to (a suffix) keeps its whole text instead."""
    from ouroboros.outcomes import derive_loop_outcome
    from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_NOTICE, exception_notice, prepare_terminal_send_event

    notice = exception_notice(ValueError("boom"))
    assert notice["record"] == "This task stopped on an unexpected error: ValueError: boom"
    usage = {"terminal_origin": TERMINAL_ORIGIN_HOST_NOTICE, "host_notice_row": notice,
             "execution_status": "infra_failed", "reason_code": "task_exception"}
    task = {"id": "t-ex", "chat_id": 7}
    base = {"type": "send_message", "chat_id": 7, "task_id": "t-ex", "text": notice["record"], "log_text": notice["record"]}
    event = prepare_terminal_send_event(tmp_path, task, notice["record"], dict(usage), dict(base), presence=False)
    assert (event["text"], event["log_text"], event["role"]) == ("This task stopped on an unexpected error.",) * 2 + ("system",)
    assert event["progress_meta"]["notice"] == {"code": "task_exception", "details": "ValueError: boom"}
    joined = notice["record"] + "\n\nPlan review was still open."
    kept = prepare_terminal_send_event(tmp_path, task, joined, dict(usage), {**base, "text": joined}, presence=False)
    assert kept["text"] == joined and "notice" not in (kept.get("progress_meta") or {})
    # The outcome is classified by its typed status and reason, not by its words (no prefix matches them now).
    outcome = derive_loop_outcome(notice["record"], usage, {})
    assert outcome["reason_code"] == "task_exception" and outcome["failure"]["kind"] == "runtime"
    review = derive_loop_outcome("Deep self-review failed: X: y", {"execution_status": "infra_failed",
                                                                  "reason_code": "deep_self_review_error"}, {})
    assert review["failure"]["kind"] == "runtime", "a deep review's own failure is the runtime's, as its old prefix said"


# --- RV4: the review's accepted findings, each pinned where it would fail without its fix ---------------------------


def test_a_variable_phrase_translates_its_template_and_never_its_words(tmp_path):
    """RV4 3: the mind's note, a name or a count is put back as written; only the constant template is translated."""
    text, said = host_notice.phrase("project_closed", "Ouroboros closed this project. {note}", step="reopen_project",
                                    note="Готово, всё сдано.")
    assert text == "Ouroboros closed this project. Готово, всё сдано."
    row = {"text": text, "role": "system", **said}
    assert host_notice.stored(row)["values"] == {"note": "Готово, всё сдано."}, "the template and values persist"
    _seed(tmp_path, "ru", {"Ouroboros closed this project. {note}": {"text": "Уроборос закрыл проект. {note}"},
                           "code:notice.step.reopen_project": {"text": "Сообщение здесь откроет его снова."}})
    assert host_notice.notice_line(row, "ru", drive_root=tmp_path) == (
        "Уроборос закрыл проект. Готово, всё сдано. Сообщение здесь откроет его снова.")


def test_a_read_never_offers_a_phrase_and_the_send_offers_its_template_in_its_own_root(tmp_path, monkeypatch):
    """RV4 3 and 19: history, search and an operation read without writing; the send offers the template once, and a
    refused offer is offered again."""
    from ouroboros import i18n_memory

    host_notice._MISSES.clear()
    text, said = host_notice.phrase("skill_review_interrupted", "Skill review: `{skill}` — interrupted", skill="alpha")
    row = {"text": text, "role": "system", **said}
    host_notice.view(row, drive_root=tmp_path)  # a read, on a Russian install
    monkeypatch.setattr(i18n_memory, "current_language", lambda: "ru")
    host_notice.view(row, drive_root=tmp_path)
    assert not i18n_memory.pending_path(tmp_path, "ru").exists(), "a read writes nothing and wakes nothing"
    offered = []
    real = i18n_memory.record_missing
    monkeypatch.setattr(i18n_memory, "record_missing", lambda root, tag, items, **_kwargs: (
        offered.append((root, [item["key"] for item in items])), {"accepted": 0, "dropped": 1, "pending": 0})[1])
    host_notice.view(row, drive_root=tmp_path, record_misses=True)
    host_notice.view(row, drive_root=tmp_path, record_misses=True)
    assert offered == [(tmp_path, ["Skill review: `{skill}` — interrupted"])] * 2, "a refused offer is offered again"
    monkeypatch.setattr(i18n_memory, "record_missing", real)
    from ouroboros import ui_translation
    woke = []  # the generator's wake is recorded, not run: a live generator would drain the queue this test reads
    monkeypatch.setattr(ui_translation, "on_language_event", lambda *event: woke.append(event))
    host_notice.view(row, drive_root=tmp_path, record_misses=True)
    host_notice.view(row, drive_root=tmp_path, record_misses=True)
    pending = json.loads(i18n_memory.pending_path(tmp_path, "ru").read_text(encoding="utf-8"))["items"]
    assert list(pending) == ["Skill review: `{skill}` — interrupted"] and pending[list(pending)[0]]["count"] == 1
    assert woke == [("missing", tmp_path, "ru")], "an accepted offer wakes the generator once"


def test_search_and_the_room_snapshot_carry_the_notice(tmp_path):
    """RV4 2 and 16: a search candidate's words are the line the bubble draws; the plan review's snapshot keeps it."""
    from ouroboros.dialogue_evidence import _row_projection
    from ouroboros.gateway.chat_search import _candidate
    from ouroboros.gateway.history_contracts import ChatSearchCandidate

    phrase = "The total budget is spent, so this turn did not start."
    entry = {"history_id": "chat:1", "row_address": "row:1@t#0", "role": "system", "direction": "system",
             "system_type": "task_not_started", "ts": "2026-11-22T10:00:00Z", "text": phrase,
             **host_notice.fields("budget_exhausted", step="raise_total_budget", details="setting: TOTAL_BUDGET")}
    found = _candidate(entry, tmp_path)
    assert found["notice"]["line"] == f"{phrase} {host_notice.STEPS['raise_total_budget']}"
    assert not validate_ingress(found, ChatSearchCandidate) and "notice" in typing.get_type_hints(ChatSearchCandidate)
    assert _row_projection(entry, "chat", 1)["notice"]["details"] == "setting: TOTAL_BUDGET"


def test_parity_fixture_projects_the_notice_and_keeps_storage_literal(tmp_path):
    from ouroboros import i18n_memory as memory
    from ouroboros.gateway.reference_contracts import HostNotice

    demo = json.loads((pathlib.Path(__file__).parent / "fixtures" / "host_notice_parity.json").read_text(encoding="utf-8"))
    lang = demo["language"]
    memory.update_memory(tmp_path, lang, lambda doc: (memory.apply_generated(doc, demo["entries"], model="mock"), doc)[1],
                         create=True, plural_select=demo["plural_select"])
    for case in demo["cases"]:
        memory.update_memory(tmp_path, lang, lambda doc: {**doc, "plural_select": case.get("plural_select", demo["plural_select"])})
        row = {"text": "🔔 " + case["text"], "notice": case["notice"], "role": "system"}
        rendered = host_notice.view(row, lang=lang, drive_root=tmp_path)["notice"]
        assert rendered["line"] == case["expected"]
        assert not validate_ingress(rendered, HostNotice)
        assert not {"line", "phrase", "step_text"} & host_notice.stored(row).keys()
        assert not host_notice.is_coalescible_machine_notice(row, {"kind": "host"})
        assert row["text"] == "🔔 " + case["text"]
        assert host_notice.view(row, lang="fr", drive_root=tmp_path)["notice"]["line"] == " ".join(
            filter(None, (case["text"], case["notice"].get("step_text"))))
    no_step = {key: entry for key, entry in demo["entries"].items() if key != "code:notice.step.try_again"}
    _seed(tmp_path, "de", no_step)
    stepped = demo["cases"][1]
    assert host_notice.notice_line(stepped, "de", drive_root=tmp_path) == "5 tasks await Low. You can try it again."
    broken = {**rendered, "parts": [{"template": "{name}"}]}
    assert validate_ingress(broken, HostNotice), "nested parts require their values map"


@pytest.mark.parametrize('fixed', [False, True], ids=['template', 'constant'])
def test_regenerate_reopens_send_offers_per_data_root_without_write_on_read(tmp_path, monkeypatch, fixed):
    from ouroboros import i18n_memory as memory, ui_translation as generator
    from ouroboros.gateway import ui_i18n
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    roots = [tmp_path / "a", tmp_path / "b"]
    wake = []
    monkeypatch.setattr(generator, "on_language_event", lambda *event: wake.append(event))
    catalog = {key: item for key, item in generator.catalog_entries().items() if item["context"]["table"] == "notice.history"}
    monkeypatch.setattr(generator, "catalog_entries", lambda: catalog)
    if fixed:
        text, said = "The restart was cancelled.", host_notice.fields("restart_cancelled")
        translated = expected = "Перезапуск отменён."
    else:
        text, said = host_notice.phrase("fixture", "Restarting worker {worker}.", worker="secret-owner-value")
        translated, expected = "Перезапуск {worker}.", "Перезапуск secret-owner-value."
    source = said["notice"].get("template", text)
    row = {"text": text, "role": "system", **said}
    assert host_notice.is_coalescible_machine_notice(row, {"kind": "host"}) is fixed
    for index, root in enumerate(roots):
        assert host_notice.view(row, lang="ru", drive_root=root)["notice"]["line"] == text
        assert not root.exists()
        with memory._memory_lock(memory.pending_path(root, "ru")):
            assert host_notice.view(row, lang="ru", drive_root=root, record_misses=True)["notice"]["line"] == text
            assert len(wake) == index
        for _ in range(2):
            host_notice.view(row, lang="ru", drive_root=root, record_misses=True)
        queued = memory.pending_path(root, "ru").read_text(encoding="utf-8")
        assert "secret-owner-value" not in queued and json.loads(queued)["items"][memory.key_text(source)]["count"] == 1
    assert wake == [("missing", root, "ru") for root in roots]

    root = roots[0]
    [(key, _pending)] = memory.take_pending(root, "ru", 1)
    _seed(root, "ru", {key: {"text": translated}})
    # An older translated entry with no producer stamp: only a proven legacy constant can be
    # reconstructed without another send. A read of any row must still leave the queue alone.
    assert host_notice.view(row, lang="ru", drive_root=root)["notice"]["line"] == expected
    app = Starlette(routes=[Route("/regenerate", ui_i18n.api_ui_i18n_regenerate_post, methods=["POST"])])
    app.state.drive_root = root
    with TestClient(app) as client:
        regenerated = client.post("/regenerate", json={"language": "ru"})
    assert regenerated.status_code == 200 and regenerated.json()["removed"] == 1
    def queue():
        return json.loads(memory.pending_path(root, "ru").read_text(encoding="utf-8"))["items"]

    requeued = set(catalog) | ({key} if fixed else set())
    assert set(queue()) == requeued
    assert host_notice.view(row, lang="ru", drive_root=root)["notice"]["line"] == text
    assert set(queue()) == requeued
    assert host_notice.view(row, lang="ru", drive_root=root, record_misses=True)["notice"]["line"] == text
    assert set(queue()) == set(catalog) | {key}
    assert len(wake) == (2 if fixed else 3)


def test_live_reopen_and_search_use_the_serving_dictionary_without_writing_on_read(chat, monkeypatch):
    from ouroboros import config, i18n_memory as memory
    from ouroboros.gateway.chat_search import _candidate

    monkeypatch.setattr(config, "DATA_DIR", chat.root / "wrong")
    monkeypatch.setattr(memory, "current_language", lambda: "ru")
    source = "Context switched to {mode}."
    text, fields = host_notice.phrase("fixture", source, terms={"mode": {"text": "Low"}}, mode="Low")
    _seed(chat.root, "ru", {source: {"text": "Выбран {mode}."}, "Low": {"text": "Низкий"}})
    message_bus.send_with_budget(1, text, role="system", system_type="context_mode_changed", progress_meta=fields)
    [frame] = [frame for frame in chat.frames if frame.get("notice")]
    assert frame["content"] == text and frame["notice"]["line"] == "Выбран Низкий."
    # Later dictionary update: the physical row still has its original source identity and English text.
    memory.update_memory(chat.root, "ru", lambda doc: (memory.set_owner_entry(doc, "Low", {"text": "Короткий"}), doc)[1])
    response = asyncio.run(make_chat_history_endpoint(chat.root)(SimpleNamespace(query_params={})))
    [row] = [row for row in json.loads(response.body)["messages"] if row.get("notice")]
    assert row["text"] == text and row["ts"] == frame["ts"] and row["notice"]["line"] == "Выбран Короткий."
    assert _candidate(row, chat.root)["notice"] == row["notice"]
    assert not memory.pending_path(chat.root, "ru").exists()


def test_authored_signed_and_untyped_rows_never_become_a_miss_but_a_fixed_notice_offers_its_phrase(tmp_path, monkeypatch):
    """A notice written before templates (``fields(code, ...)`` with its constant phrase as the row's text, as
    ``Promotion to Stable failed.`` and the budget refusal still are) is offered by that phrase on a send, as before
    templates; its details, an authored or signed row, and a bare row without a notice are never offered."""
    from ouroboros import i18n_memory as memory, ui_translation

    woke = []  # Keep the real pending file for inspection, without a worker draining it.
    monkeypatch.setattr(ui_translation, "on_language_event", lambda *event: woke.append(event))
    monkeypatch.setattr(host_notice, "_MISSES", {})
    text = "Words signed by a source."
    for tags in ({"role": "user"}, {"role": "assistant"}, {"role": "system", "narration": True},
                 {"role": "system", "system_type": "agent_note_received"}, {"role": "system", "provenance": "agent_note"},
                 {"role": "system", "system_type": "safety_notice"}, {"role": "system", "system_type": "skill_notice"}):
        row = {"text": text, **tags, **host_notice.fields("fixture", template="Template visible to generator.")}
        assert host_notice.view(row, lang="ru", drive_root=tmp_path, record_misses=True) == {}
    untyped = {"text": "Owner value /private/path 12:00", "role": "system"}
    assert host_notice.view(untyped, lang="ru", drive_root=tmp_path, record_misses=True) == {}
    assert host_notice.notice_line(untyped, "ru", drive_root=tmp_path, record_misses=True) == untyped["text"]
    assert not memory.pending_path(tmp_path, "ru").exists()

    monkeypatch.setattr(memory, "current_language", lambda: "ru")
    fixed = {"text": "Promotion to Stable failed.", "role": "system", "system_type": "promotion_notice",
             **host_notice.fields("promotion_failed", details="origin: ref error /tmp/x")}
    assert host_notice.view(fixed, lang="ru", drive_root=tmp_path)["notice"]["line"] == fixed["text"]
    assert not memory.pending_path(tmp_path, "ru").exists(), "a read offers nothing"
    assert not woke
    sent = host_notice.view(fixed, lang="ru", drive_root=tmp_path, record_misses=True)["notice"]
    assert sent["line"] == fixed["text"], "while the phrase has no translation the row stays English"
    queue = json.loads(memory.pending_path(tmp_path, "ru").read_text(encoding="utf-8"))["items"]
    assert list(queue) == ["Promotion to Stable failed."], "its phrase is offered, never its details"
    assert woke == [("missing", tmp_path, "ru")]
    budget = {"text": "The total budget is spent, so this turn did not start.", "role": "system",
              **host_notice.fields("budget_exhausted", step="raise_total_budget")}
    unpaused = {"text": "Paused: the authority could not be read.", "role": "system", "system_type": "task_pause_notice",
                "pause_reason": "authority"}
    offered = []
    monkeypatch.setattr(memory, "record_missing", lambda root, tag, items, **_kw: (
        offered.append([item["key"] for item in items]), {"accepted": 0, "dropped": 0, "pending": 0})[1])
    # The phrase was bought by a later dictionary revision: the same row reads it, and a new phrase is offered again.
    memory.update_memory(tmp_path, "ru", lambda doc: (memory.apply_generated(
        doc, {"Promotion to Stable failed.": {"text": "Продвижение в Stable не удалось."}}, model="mock"), doc)[1], create=True)
    assert host_notice.view(fixed, lang="ru", drive_root=tmp_path)["notice"]["line"] == "Продвижение в Stable не удалось."
    other = {**fixed, "text": "Development is promoted to Stable.", **host_notice.fields("promoted", details="sha")}
    for row in (other, budget):
        host_notice.view(row, lang="ru", drive_root=tmp_path, record_misses=True)
    assert offered == [["Development is promoted to Stable."],
                      ["The total budget is spent, so this turn did not start.", "code:notice.step.raise_total_budget"]], (
        "the phrase and its step, never a detail")
    assert host_notice.view(unpaused, lang="ru", drive_root=tmp_path, record_misses=True) == {}, "a pause row has no notice to offer"


def test_a_clause_of_only_slots_is_rendered_and_never_offered_and_sentinels_are_terms_by_origin(tmp_path, monkeypatch):
    """``{setting}: {old} → {new}.`` has no word to translate: it is not sent to the generator and shows its values as
    written; a side the app named itself (``empty``, ``not set``) is translated as a term, a value the owner wrote
    that happens to say the same stays literal."""
    from ouroboros import i18n_memory as memory
    from ouroboros.gateway.owner_settings import settings_change_notice

    monkeypatch.setattr(memory, "current_language", lambda: "ru")
    host_notice._MISSES.clear()
    text, said = settings_change_notice({"EXAMPLE_KEY": {"old": "owner-old-value", "new": ""}}, {"actor": "owner"})
    row = {"text": text, "role": "system", **said}
    assert text == "EXAMPLE_KEY: owner-old-value → empty. Changed by you."
    _seed(tmp_path, "ru", {"Changed by you.": {"text": "Изменено вами."}, "empty": {"text": "пусто"},
                          "not set": {"text": "не задано"}})
    sent = host_notice.view(row, lang="ru", drive_root=tmp_path, record_misses=True)["notice"]
    assert sent["line"] == "EXAMPLE_KEY: owner-old-value → пусто. Изменено вами."
    assert sent["parts"][0]["terms"] == {"new": {"text": "empty"}}
    offered = []
    monkeypatch.setattr(memory, "record_missing", lambda root, tag, items, **_kw: (
        offered.append(sorted(item["key"] for item in items)), {"accepted": 0, "dropped": 0, "pending": 0})[1])
    host_notice.view(row, lang="de", drive_root=tmp_path, record_misses=True)
    assert offered == [["Changed by you.", "empty"]], "the clause and the owner's value are no request; the app's word is"
    same_words = {"text": "A: not set → empty.", "role": "system",
                  **host_notice.fields("fixture", template="{setting}: {old} → {new}.",
                                      values={"setting": "A", "old": "not set", "new": "empty"},
                                      terms={"old": {"text": "not set"}, "new": {"text": "empty"}})}
    assert host_notice.notice_line(same_words, "ru", drive_root=tmp_path) == "A: не задано → пусто."
    copied = {**same_words, "notice": {**same_words["notice"], "terms": {}}}
    assert host_notice.notice_line(copied, "ru", drive_root=tmp_path) == "A: not set → empty."


def test_an_unchanged_skill_lifecycle_row_keeps_its_extra_message_as_written(tmp_path, monkeypatch):
    """The virtual lifecycle row says its fixed phrase from the catalog in every language; the job's own message
    follows as written, never a request to the generator."""
    from ouroboros import i18n_memory as memory
    from ouroboros.gateway import history
    from ouroboros.skill_lifecycle_queue import LifecycleJob

    monkeypatch.setattr(memory, "current_language", lambda: "ru")
    host_notice._MISSES.clear()
    _seed(tmp_path, "ru", {host_notice.HISTORY_TEMPLATES["skill_running"]: {"text": "Навык {kind}: `{target}` — идёт"},
                           "review": {"text": "проверка"}, "alpha": {"text": "Имя не переводится"}})
    import ouroboros.skill_lifecycle_queue as queue

    job = LifecycleJob(id="job", kind="review", target="alpha", status="running", chat_id=1, message="Two words remain.")
    monkeypatch.setattr(queue, "_active", job)
    row = history._active_lifecycle_row(lambda chat_id, row: True, tmp_path)
    assert row["text"] == "Skill review: `alpha` — running — Two words remain.", "the English row is as the reader knew it"
    assert row["notice"]["code"] == "skill_lifecycle"
    assert row["notice"]["parts"][0]["template"] == host_notice.HISTORY_TEMPLATES["skill_running"]
    assert row["notice"]["line"] == "Навык проверка: `alpha` — идёт — Two words remain."
    assert row["lifecycle"]["kind"] == "review"
    assert not memory.pending_path(tmp_path, "ru").exists()
    monkeypatch.setattr(queue, "_active", LifecycleJob(**{**vars(job), "error": "raw failure /tmp"}))
    failed = history._active_lifecycle_row(lambda chat_id, row: True, tmp_path)
    assert failed["notice"]["code"] == "skill_operation_error" and "Two words remain." not in failed["text"]
    assert failed["notice"]["details"] == "raw failure /tmp"
    assert failed["notice"]["line"] == "Навык проверка: `alpha` — идёт"
    monkeypatch.setattr(queue, "_active", LifecycleJob(**{**vars(job), "kind": "unrecognized data"}))
    unknown = history._active_lifecycle_row(lambda chat_id, row: True, tmp_path)
    assert unknown["notice"]["line"] == "Навык unrecognized data: `alpha` — идёт — Two words remain."
    assert "terms" not in unknown["notice"]["parts"][0]
    assert not memory.pending_path(tmp_path, "ru").exists()


@pytest.mark.parametrize(("message", "error", "started_at", "phase"), [
    ("  enable {target}\twith\n  spaces  ", "", "", "running"),
    (" \t ", "", "", "running"),
    ("Do not include this", "enable\n  {target}", "", "running"),
    ("  Pending  ", "", "2000-01-01T00:00:00Z", "stale"),
])
def test_the_same_dictionary_localizes_live_and_active_skill_progress(
    chat, monkeypatch, message, error, started_at, phase,
):
    from ouroboros import i18n_memory, skill_lifecycle_queue
    from supervisor import worker_chat_lane

    monkeypatch.setattr(worker_chat_lane, "_WORKER_BUS", None)
    frames, tmp_path = chat.frames, chat.root
    language = "ru"
    monkeypatch.setattr(i18n_memory, "current_language", lambda: language)
    offers = []
    monkeypatch.setattr(i18n_memory, "record_missing", lambda *a, **k: (
        offers.append((a, k)), {"accepted": 0, "dropped": 0})[1])
    scope = '[data-system-type="skill_lifecycle"]'
    template = host_notice.HISTORY_TEMPLATES[f"skill_{phase}"]
    label = {"running": "в работе", "stale": "без обновлений"}[phase]
    translations = {template: {"text": f"Навык {{kind}}: `{{target}}` — {label}"},
                    "enable": {"text": "другое значение"},
                    f"enable{i18n_memory.SCOPE_SEPARATOR}{scope}": {"text": "включение"}}
    _seed(tmp_path, language, translations)
    job = skill_lifecycle_queue.LifecycleJob(
        id="job-2", kind="enable", target="enable", status="running", chat_id=1,
        message=message, error=error, started_at=started_at,
        group_id="group-2", task_id="origin-2", root_task_id="root-2",
        presentation_owner_task_id="root-2", origin_task_id="origin-2", origin_root_task_id="root-2",
    )
    monkeypatch.setattr(skill_lifecycle_queue, "_active", job)
    skill_lifecycle_queue._notify_chat_progress(job, "running")
    [frame] = [frame for frame in frames if frame.get("system_type") == "skill_lifecycle"]

    def rows():
        response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={})))
        assert response.status_code == 200
        return [row for row in json.loads(response.body)["messages"] if row.get("system_type") == "skill_lifecycle"]

    read = rows()
    [active] = [row for row in read if row.get("lifecycle_virtual")]
    [stored] = [row for row in read if not row.get("lifecycle_virtual")]
    suffix = "" if error else f" — {message}"
    assert frame["content"] == stored["text"] == active["text"] == f"Skill enable: `enable` — {phase}{suffix}"
    assert frame["notice"] == stored["notice"] == active["notice"]
    assert active["notice"]["line"] == f"Навык включение: `enable` — {label}{suffix}"
    assert all(row["task_id"] == "skill_lifecycle_enable_enable_job-2" for row in (frame, stored, active))
    keys = ("id", "kind", "target", "chat_id", "group_id", "presentation_owner_task_id", "origin_task_id",
            "origin_root_task_id", "task_id", "root_task_id", "status", "phase", "message", "error")
    assert [{key: row["lifecycle"][key] for key in keys} for row in (frame, stored, active)] == [
        {**{key: getattr(job, key) for key in keys if key != "phase"}, "phase": phase}] * 3
    if error:
        assert active["notice"]["details"] == error
    else:
        assert active["notice"]["parts"][1]["values"] == {"message": message}

    # A room read with no dictionary does not offer misses, including for the virtual row.
    language = "de"
    assert all(row["notice"]["line"] == row["text"] for row in rows())
    assert len(frames) == 1 and not offers
    assert job.message == message and job.error == error


def test_a_refused_turn_keeps_its_step_in_the_result_and_the_key_in_details():
    """RV4 4: the result is the canonical record (phrase and step); the setting's key is the notice's detail."""
    said = host_notice.budget_spent()
    assert said["record"] == f"{said['text']} {host_notice.STEPS['raise_total_budget']}"
    assert said["notice"] == {"code": "budget_exhausted", "step": "raise_total_budget", "details": "setting: TOTAL_BUDGET"}


def test_an_update_outcome_is_worded_from_its_observed_outcome_and_its_verified_stash():
    """RV4 6, RVD4 6 and Fable N1: the phrase follows the outcome the boot branch observed, never a finalized flag
    alone; a deferred rollback has only recorded its switch; "not lost" is said only of a stash Git verifiably kept."""
    from supervisor.update_merge import boot_outcome_notice

    said = lambda **result: boot_outcome_notice({"stash_note": "the note", **result})["text"]
    assert said(finalized=True, stash_restore_status="restored") == "The update is in place, and your local changes were put back."
    assert said(finalized=True, observed={"outcome": "applied"}) == "The update is in place."
    assert said(finalized=True, observed={"outcome": "rolled_back"}) == "The last update was rolled back."
    assert said(finalized=True, observed={"outcome": "not_applied"}) == "The last update was not applied."
    assert said(rolled_back=True, rollback_deferred=True) == "The last update will be rolled back as the app restarts."
    assert said(rolled_back=True) == "The last update was rolled back."
    assert said(finalized=False, stash_restore_status="preserved") == (
        "The last update did not finish cleanly; Git kept your local changes aside, so they are not lost.")
    assert said(finalized=True, stash_restore_status="incomplete") == (
        "The update is in place; your local changes have not been put back yet.")
    kept = boot_outcome_notice({"finalized": False, "stash_restore_status": "preserved", "stash_note": "git stash apply X"})
    assert kept["progress_meta"]["notice"]["details"] == "git stash apply X" and "Details" not in kept["text"]


def test_a_second_boot_after_a_rollback_and_a_deferred_rollback_say_what_happened(monkeypatch):
    """RVD4 6 on the boot branches themselves: the restored generation's marker cleanup observed a rollback, and the
    boot-smoke door that only recorded its switch leaves HEAD on the update until the restart."""
    from ouroboros import deployment_policy
    from supervisor import update_merge

    monkeypatch.setattr(update_merge, "_log_supervisor", lambda _row: True)
    monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: "")
    monkeypatch.setattr(update_merge, "clear_update_tx", lambda: True)
    monkeypatch.setattr(update_merge._checkout, "boot_checkout_refusal", lambda _repo: "")
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("valid", {
        "phase": update_merge.MARKER_CLEANUP_RETRY_PHASE, "gate_blocked_reason": "rollback_restart_pending",
        "gate_blocked_detail": "rolled back to 0123456789ab", "attempt_id": "a1", "pre_update_sha": "0123456789ab"}))
    cleanup = update_merge._finalize_managed_update_locked(True)
    assert cleanup["finalized"] is True and cleanup["observed"]["outcome"] == "rolled_back"
    assert update_merge.boot_outcome_notice(cleanup)["text"] == "The last update was rolled back."
    monkeypatch.setattr(update_merge, "_boot_smoke_rollback",
                        lambda _tx, _reason: (True, "authority switch recorded", {"rollback_deferred": True}))
    monkeypatch.setattr(update_merge._g, "git_capture", lambda _cmd: (0, "f" * 40, ""))
    deferred = update_merge._finalize_pending_boot_smoke(
        {"merge_commit": "e" * 40, "strategy": "replace", "boot_attempts": 1}, True)
    assert deferred["rolled_back"] is True and deferred["rollback_deferred"] is True
    assert update_merge.boot_outcome_notice(deferred)["text"] == "The last update will be rolled back as the app restarts."


KEPT_SHA = "0123456789abcdef0123"
KEPT_NOTE = ('conflicting paths: "a.py"; the original local changes remain in stash 0123456789ab and current files '
             f"should be inspected before recovering with `git stash apply {KEPT_SHA}`\nGit diagnostics:\nCONFLICT (content)")


def test_only_a_kept_stash_sends_the_owner_to_its_git_command_and_the_window_line_stays_one_line():
    """RV4 15 and RVD4 15 (Q1=C): a kept stash carries the step and its exact command as the notice's typed one-line
    instruction (an interrupted apply's step asks a look at the current files first), the whole note as its details; a
    restored stash, an unfinished restore or a rollback that reports no kept stash carries neither. A finished rollback
    offers the command only for a stash just kept and fully checked, never from its saved record or after a partial
    apply (``tests/test_update_stash_recovery.py``). The closed table still refuses a step nobody wrote,
    and the window's line holds no command and names no Details."""
    from supervisor.update_merge import boot_outcome_notice

    command = f"git stash apply {KEPT_SHA}"
    kept = boot_outcome_notice({"finalized": True, "stash_restore_status": "preserved", "stash_note": KEPT_NOTE,
                                "stash_command": command, "stash_interrupted": False})
    assert kept["progress_meta"]["notice"] == {
        "code": "managed_update_finalized", "step": "restore_kept_changes", "details": KEPT_NOTE, "instruction": command}
    interrupted = boot_outcome_notice({"finalized": True, "stash_restore_status": "preserved", "stash_note": KEPT_NOTE,
                                       "stash_command": command, "stash_interrupted": True})["progress_meta"]["notice"]
    assert (interrupted["step"], interrupted["instruction"]) == ("inspect_then_restore_kept_changes", command)
    assert "check the current files first" in host_notice.STEPS["inspect_then_restore_kept_changes"]
    for result in ({"finalized": True, "stash_restore_status": "restored", "stash_note": "local changes restored"},
                   {"rolled_back": True, "stash_note": "rolled back to 0123456789ab"},
                   {"finalized": False, "stash_restore_status": "incomplete", "stash_note": "Do not apply it.",
                    "stash_command": command}):
        notice = boot_outcome_notice(result)["progress_meta"]["notice"]
        assert "step" not in notice and "instruction" not in notice, result
    with pytest.raises(ValueError):
        host_notice.notice("managed_update_finalized", step="restore_changes", details=KEPT_NOTE)
    assert host_notice.notice("c", instruction=" git stash\n apply  x ")["instruction"] == "git stash apply x", "one line"
    line = host_notice.notice_line({"text": kept["text"], "role": "system", **kept["progress_meta"]}, "")
    assert line == f"{kept['text']} {host_notice.STEPS['restore_kept_changes']}" and "git stash" not in line
    assert "Details" not in host_notice.STEPS["restore_kept_changes"]
    assert host_notice.stored({"notice": kept["progress_meta"]["notice"]})["instruction"] == command, "history keeps it"


def test_crash_recovery_keeps_the_record_a_notice_row_was_sent_with(tmp_path, monkeypatch):
    """RV4 7: the outbox and the delivered receipt keep the canonical record beside the phrase; recovery adopts it."""
    from ouroboros import working_checkpoint
    from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_NOTICE, exception_notice, prepare_terminal_send_event
    from supervisor import terminal_delivery

    notice = exception_notice(ValueError("boom"))
    usage = {"terminal_origin": TERMINAL_ORIGIN_HOST_NOTICE, "host_notice_row": notice}
    event = prepare_terminal_send_event(tmp_path, {"id": "t-rec", "chat_id": 7}, notice["record"], usage,
                                        {"type": "send_message", "chat_id": 7, "text": notice["record"]}, presence=False)
    assert event["terminal_record"] == notice["record"] and event["text"] == notice["text"]
    monkeypatch.setattr(terminal_delivery, "terminal_answer_receipts", lambda root, task_id: {"owed": [
        {**event, "delivery_id": "final:task:t-rec", "registered_at": "2026-11-22T10:00:00Z"}]})
    assert working_checkpoint.registered_answer(tmp_path, "t-rec")["text"] == notice["record"]
    monkeypatch.setattr(terminal_delivery, "terminal_answer_receipts", lambda root, task_id: {"owed": [
        {"text": "An older row's text.", "delivery_id": "final:task:t-old", "registered_at": "2026-11-22T10:00:00Z"}]})
    assert working_checkpoint.registered_answer(tmp_path, "t-old")["text"] == "An older row's text.", "older rows as before"


def test_a_typed_answer_is_never_classified_by_an_old_prefix():
    """RV4 8 and RVD4 8: the prefix table reads only text whose producer typed nothing. The loop stamps its model's
    final answer ``model_final`` and no status (``_handle_text_response``); that answer quoting an old host prefix stays
    the model's answer. Host text that typed nothing keeps the old reading."""
    from ouroboros.loop_messages import _handle_text_response
    from ouroboros.outcomes import derive_loop_outcome

    text, usage, trace = _handle_text_response("⚠️ Error during processing: quoted from a log", {"reasoning_notes": []}, {})
    assert usage == {"terminal_origin": "model_final"}, "the loop's own stamping, no execution status"
    assert derive_loop_outcome(text, usage, trace)["outcome_axes"]["execution"]["status"] == "ok"
    typed = derive_loop_outcome(text, {"execution_status": "ok", "reason_code": "final_message"}, {})
    assert typed["outcome_axes"]["execution"]["status"] == "ok"
    untyped = derive_loop_outcome("⚠️ Error during processing: RuntimeError: x", {}, {})
    assert untyped["outcome_axes"]["execution"]["status"] == "infra_failed"


def test_a_failed_review_keeps_its_notice_with_its_ledger_record(tmp_path):
    """RV4 9: the review's ledger suffix joins the failure's record and details, so the notice survives."""
    from ouroboros.deep_self_review import deep_review_unavailable, with_review_record
    from ouroboros.task_finalization import prepare_terminal_send_event

    text, usage = deep_review_unavailable("subscription_window_exhausted")
    joined = with_review_record(text, usage, "rv-1")
    assert joined == usage["host_notice_row"]["record"] and joined.endswith("Review record: rv-1 (surface=system)")
    assert usage["host_notice_row"]["notice"]["details"] == "subscription_window_exhausted; Review record: rv-1 (surface=system)"
    event = prepare_terminal_send_event(tmp_path, {"id": "t-rv", "chat_id": 7}, joined, usage,
                                        {"type": "send_message", "chat_id": 7, "text": joined}, presence=False)
    assert event["text"] == "Deep self-review cannot run on this reviewer row." and "notice" in event["progress_meta"]


def test_a_provider_outage_says_a_stable_phrase_with_its_diagnostic_behind_details():
    """RV4 10: the provider's own words (its last code, a plan note) and the task's id are details, never the line."""
    from ouroboros.task_finalization import send_provider_death_notice

    sent = []
    ctx = SimpleNamespace(send_with_budget=lambda chat_id, text, **kw: sent.append((text, kw)))
    diagnostic = "⏳ The provider kept answering 529 overloaded_error; Ouroboros waited 12 minutes."
    assert send_provider_death_notice(ctx, 7, "t-down", {"terminal_provider_notice": diagnostic})
    [(text, kw)] = sent
    assert text == "A model-provider outage stopped this task; its partial work and workspace files are kept."
    notice = kw["progress_meta"]["notice"]
    assert notice["step"] == "inspect_task" and diagnostic in notice["details"] and "task t-down" in notice["details"]


def test_fixed_provider_and_restart_notices_regenerate_from_real_sent_rows(chat, monkeypatch):
    from ouroboros import i18n_memory as memory, ui_translation as generator
    from ouroboros.gateway import ui_i18n
    from ouroboros.task_finalization import send_provider_death_notice
    from supervisor import queue, worker_chat_lane

    root = chat.root
    monkeypatch.setattr(memory, "current_language", lambda: "ru")
    monkeypatch.setattr(generator, "on_language_event", lambda *_: None)
    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [])
    ctx = SimpleNamespace(DRIVE_ROOT=root, send_with_budget=message_bus.send_with_budget)
    monkeypatch.setattr(worker_chat_lane, "_pool", lambda: ctx)
    monkeypatch.setattr(queue, "enqueue_with_admission_receipt",
                        lambda _task, *, durable: {"_admission_blocked": RAW})
    worker_chat_lane._defer_chat_for_restart({"id": "retained-turn"}, 1, {"client_message_id": "owner-msg"})
    for cause in ("bad_request", "request_too_large", "content_filter", "diagnostic:invalid_value", "local_capacity", "server_error"):
        assert send_provider_death_notice(ctx, 1, "retained", {"terminal_origin": "model_final", "text": "retained answer",
            "terminal_provider_cause": cause, "terminal_provider_notice": RAW})

    live = [frame for frame in chat.frames if frame.get("notice")]
    fixed, raw = live[:-1], live[-1]
    assert [frame["notice"]["code"] for frame in fixed] == ["turn_not_accepted", "provider_request_refused",
        "provider_request_too_large", "provider_content_refusal", "provider_request_refused", "local_model_capacity"]
    assert all(RAW in frame["notice"]["details"] and RAW not in frame["content"] for frame in fixed)
    assert raw["content"] == RAW and raw["notice"]["code"] == "provider_server_error"
    steps = {f"code:notice.step.{step}" for frame in fixed if (step := frame["notice"].get("step"))}
    keys = steps | {frame["content"] for frame in fixed}
    queue_path = memory.pending_path(root, "ru")
    queued = dict(memory.take_pending(root, "ru", 100))
    assert set(queued) == keys and RAW not in json.dumps(queued) and "retained answer" not in json.dumps(queued)
    assert all(item["count"] == 1 for item in queued.values())

    # These older generated entries have no producer marks. After Regenerate the same stored rows can pick up
    # fresh translations from the known catalog keys, without another send or a write triggered by history.
    entries = {key: {"text": "Перевод: " + item["context"]["source"]} for key, item in queued.items()}
    _seed(root, "ru", entries)
    catalog = {key: item for key, item in generator.catalog_entries().items() if key in keys}
    assert set(catalog) == keys
    monkeypatch.setattr(generator, "catalog_entries", lambda: catalog)
    regenerate = ui_i18n._regenerate_sync(root, {"language": "ru"})
    assert regenerate.status_code == 200 and json.loads(regenerate.body)["removed"] == len(keys)
    pending = queue_path.read_bytes()
    assert set(json.loads(pending)["items"]) == keys and RAW not in pending.decode()
    for translated in (False, True):
        if translated:
            _seed(root, "ru", entries)
        response = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params={})))
        rows = [row for row in json.loads(response.body)["messages"] if row.get("notice")]
        assert [row["text"] for row in rows] == [frame["content"] for frame in live]
        assert [row["notice"]["phrase"] for row in rows[:-1]] == [
            entries[row["text"]]["text"] if translated else row["text"] for row in rows[:-1]]
        assert rows[-1]["notice"]["phrase"] == RAW and queue_path.read_bytes() == pending
    assert host_notice.is_coalescible_machine_notice(rows[0], {"kind": "host"})


def test_a_full_local_slot_is_worded_as_local_capacity_never_a_provider_outage(tmp_path):
    """RVD4 10: the terminal's typed cause words the incident. The loop's own provider terminal over a full local model
    slot (nothing dispatched) stamps the install's capacity; with a retained model answer as the primary, the incident
    names that capacity, not a provider outage, while a provider terminal keeps the outage phrase."""
    from ouroboros.task_finalization import send_provider_death_notice, terminal_result_fields
    from tests.test_delivery_forced_finalization import _forced_test_context

    slot = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_provider_code": "model_capacity_unavailable",
            "_last_llm_attempt_custody": "released"}  # what loop_llm_call stamps from the limiter's refusal
    loop, _registry, limit_ctx, _trace = _forced_test_context(tmp_path, usage=dict(slot))
    _text, usage, _trace = loop._handle_provider_unavailable(
        limit_ctx, error_kind="transport_unavailable", wait_cause="transport_unavailable", waited_sec=60.0)
    assert (usage["reason_code"], usage["terminal_provider_cause"]) == ("provider_unavailable", "local_capacity")
    sent = []
    ctx = SimpleNamespace(send_with_budget=lambda chat_id, text, **kw: sent.append((text, kw)))
    assert send_provider_death_notice(ctx, 7, "t-slot", {**terminal_result_fields(usage), "terminal_origin": "model_final"})
    assert send_provider_death_notice(ctx, 7, "t-down", {"terminal_origin": "model_final", "terminal_provider_notice": "529"})
    (local, local_kw), (outage, outage_kw) = sent
    assert "outage" not in local and "the model queue could not start its last request" in local
    assert local_kw["progress_meta"]["notice"]["code"] == "local_model_capacity"
    assert outage.startswith("A model-provider outage stopped this task") and outage_kw["progress_meta"]["notice"]["code"] == "provider_outage"


def test_fixed_queue_boot_and_inline_sends_and_resume_vocabulary_regenerate(chat, monkeypatch):
    from ouroboros import i18n_memory as memory, server_boot, ui_translation as generator, work_stop
    from ouroboros.gateway import ui_i18n
    from ouroboros.pause_notices import RESUME_REFUSAL_WORDS
    from ouroboros.tools import review_change
    from supervisor import inline_carrier, queue, state

    root = chat.root
    monkeypatch.setattr(memory, "current_language", lambda: "ru")
    monkeypatch.setattr(generator, "on_language_event", lambda *_: None)
    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [])
    monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": 1})
    monkeypatch.setattr(queue, "load_state", state.load_state)
    monkeypatch.setattr(queue, "enqueue_with_admission_receipt", lambda *_a, **_k: {"_admission_blocked": RAW})
    ctx = SimpleNamespace(DRIVE_ROOT=root, send_with_budget=message_bus.send_with_budget)
    monkeypatch.setattr(inline_carrier, "_pool", lambda: ctx)

    def bad_reviewer(_name):
        raise review_change.ReviewChangeArgumentError(RAW)

    monkeypatch.setattr(review_change, "system_review_row", bad_reviewer)
    assert queue.queue_deep_self_review_task("check", force=True, chat_id=1, reviewer="invalid") is None
    assert queue.queue_deep_self_review_task("check", force=True, chat_id=1) is None
    server_boot.publish_boot_stash_notice({"finalized": True, "stash_restore_status": "preserved",
                                         "stash_command": "git stash apply kept", "stash_note": RAW})
    inline_carrier._disclose({"id": "t-inline", "chat_id": 1}, inline_carrier.EXECUTOR_INLINE_DEGRADED, RAW)

    live = [frame for frame in chat.frames if frame.get("notice")]
    assert [frame["notice"]["code"] for frame in live] == ["deep_self_review_unavailable", "deep_self_review_not_admitted",
                                                        "managed_update_finalized", "conversation_degraded_executor"]
    assert all(RAW in frame["notice"]["details"] and "template" not in frame["notice"] for frame in live)
    sent = dict(memory.take_pending(root, "ru", 100))
    phrases = {memory.key_text(frame["content"]) for frame in live}
    assert set(sent) == phrases | {"code:notice.step.choose_reviewer", "code:notice.step.restore_kept_changes"}
    assert RAW not in json.dumps(sent) and "git stash apply kept" not in json.dumps(sent)
    for frame in live[:3]:
        row = {"role": "system", "type": frame["system_type"], "text": frame["content"], "notice": frame["notice"]}
        assert host_notice.is_coalescible_machine_notice(row, {"kind": "host"})

    resume_keys = set()
    control = {"hold": "same"}
    for refusal, expected in (
        *(({"error": error}, text) for error, text in RESUME_REFUSAL_WORDS.items()),
        ({"error": "update_in_progress"}, "An update is in progress; press Resume after the restart."),
        ({"error": "selection_owner_held"}, "A separate stop still holds this task. This selection does not release it."),
        ({"error": "root_still_paused"},
         "Waiting for Ouroboros or you to resume it. If the main task is paused, use Resume on it first; "
         "if it is already starting, try again once it works."),
        ({"error": "root_resume_grant_missing"}, "The helper is still paused."),
        ({"error": "root_resume_grant_missing", "action": "resume_root_first"},
         "The helper is still paused. Use Resume on the main task first."),
        ({"error": "root_resume_grant_missing", "action": "resume_child_directly"},
         "The helper is still paused. Use Resume on the helper's card if it is available."),
        ({"error": "dispatch_outcome_unknown", "refusal_basis": "dispatch_unconfirmed"},
         "An earlier assignment may already have reached a worker"),
        ({"error": "lifetime_exhausted", "refusal_basis": "lifetime_exhausted"}, work_stop.APP_STOP_LIFETIME_DETAIL),
    ):
        outcome = work_stop.resume_outcome({"ok": False, **refusal})
        attempt = work_stop.attempt_record(outcome, at="2026-12-18T10:00:00Z", answered_at="2026-12-18T10:00:01Z",
                                           by={"actor": "owner"}, control=control)
        assert outcome["message"] == "Resume refused: " + expected
        assert work_stop.last_resume(attempt, control)["text"] == expected
        resume_keys.update((memory.key_text(outcome["message"]), memory.key_text(expected)))

    dynamic = work_stop.resume_outcome({"ok": False, "error": "external_runs_unsettled",
                                        "runs": [{"run_id": "private-run-318", "state": "running"}]})["message"]
    assert "private-run-318" in dynamic
    catalog = generator.catalog_entries()
    assert resume_keys <= catalog.keys() and memory.key_text(dynamic) not in catalog
    _seed(root, "ru", {memory.key_text(dynamic): {"text": "Старый перевод."}})
    regenerate = ui_i18n._regenerate_sync(root, {"language": "ru"})
    assert regenerate.status_code == 200
    pending = json.loads(memory.pending_path(root, "ru").read_bytes())["items"]
    assert phrases | resume_keys <= pending.keys()
    pending_json = json.dumps(pending)
    assert all(private not in pending_json for private in (RAW, "git stash apply kept", "private-run-318"))


def test_a_refused_evolution_start_says_a_phrase_with_its_lock_reason_behind_details(monkeypatch):
    """RV4 12: the state lock's reason is the notice's detail, never the words of the command's or switch's reply."""
    from supervisor import events_runtime_controls, evolution_lifecycle, state

    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")

    def refused(*_a, **_k):
        raise state.StateUnavailable("lock_timeout")

    monkeypatch.setattr(state, "update_state", refused)
    refusal = events_runtime_controls.owner_evolution_start("tidy", source="owner_chat")
    assert "lock_timeout" not in refusal["text"] and refusal["notice"]["details"] == "lock_timeout"


def test_an_agent_evolution_start_that_hits_the_state_lock_says_the_owners_phrase(monkeypatch):
    """RVD4 12: the agent's own start whose activation the state lock refused sends the phrase the owner's start sends,
    with the lock's reason behind Details, never "ON" with the raw reason."""
    from supervisor import events_runtime_controls, evolution_lifecycle, state

    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(evolution_lifecycle, "evolution_stop_reason", lambda *_a: "")
    monkeypatch.setattr(evolution_lifecycle, "start_evolution_campaign", lambda *_a, **_k: {"id": "c1"})

    def refused(*_a, **_k):
        raise state.StateUnavailable("lock_timeout")

    monkeypatch.setattr(state, "update_state", refused)
    sent = []
    ctx = SimpleNamespace(send_with_budget=lambda chat, text, **kw: sent.append((text, kw)),
                          load_state=lambda: {"owner_chat_id": 7, "evolution_owner_stopped": False})
    events_runtime_controls._handle_toggle_evolution({"enabled": True, "objective": "tidy", "source": "agent_tool"}, ctx)
    [(text, kw)] = sent
    assert text == "Evolution did not turn on: the runtime state could not be saved." and "lock_timeout" not in text
    assert kw["progress_meta"]["notice"] == {"code": "evolution_start_unsaved", "details": "lock_timeout"}


def test_a_split_custody_row_never_inherits_the_answers_notice():
    """RV4 18: a custody row says its own fact; the answer's step and raw details stay the answer's."""
    from supervisor.events_chat_delivery import bundled_rows

    answer, rows = bundled_rows({"type": "send_message", "chat_id": 7, "task_id": "t-c", "delivery_id": "final:task:t-c",
                                 "text": "The total budget is spent.", "terminal_custody_notice": "A delegated run may be live.",
                                 "progress_meta": host_notice.fields("budget_exhausted", step="raise_total_budget")})
    assert answer["progress_meta"]["notice"]["code"] == "budget_exhausted"
    assert rows and "notice" not in rows[0]["progress_meta"]


def test_only_a_retained_row_with_a_typed_notice_carries_one():
    from copy import deepcopy

    from supervisor.events_chat_delivery import RETAINED_WORK_FIELD, bundled_rows

    typed = host_notice.lines_fields("retained_work", [[host_notice.clause("Work was kept.")]])["notice"]
    for extra in ({}, {"notice": "words"}, {"notice": typed}):
        event = {"type": "send_message", "chat_id": 7, "task_id": "t-k", "delivery_id": "final:task:t-k",
                 "text": "Done.", "progress_meta": host_notice.fields("answer_notice"),
                 RETAINED_WORK_FIELD: {"id": "retained-work:turn:one", "text": "Work was kept.", **extra}}
        before = deepcopy(event)
        answer, (row,) = bundled_rows(event)
        meta = row["progress_meta"]
        assert meta["terminal_receipt"] == "retained_work"
        if extra.get("notice") == typed:
            assert meta["notice"] == typed
        else:
            assert "notice" not in meta
        assert answer["progress_meta"] == before["progress_meta"] and event == before


def test_a_version_switch_chooses_its_words_by_its_typed_cause_and_its_step_by_who_pressed(tmp_path, monkeypatch):
    """RV4 20 and 21: free text that happens to equal a known sentence is Git's output, kept whole in details; an
    automatic rollback has no "press it again"."""
    from ouroboros import store_switch
    from supervisor import message_bus as bus

    sent = []
    monkeypatch.setattr(bus, "send_with_budget", lambda chat, text, **kw: sent.append((text, kw)))
    progress = {"outcomes": [
        {"intent": {"door": "boot_smoke_rollback", "target_ref": "v7.6.0"}, "message": "the export failed twice and was abandoned"},
        {"intent": {"door": "ui_rollback", "target_ref": "v7.6.0"}, "reason": "second_failure"},
        {"intent": {"door": "update_replace", "target_ref": "v7.6.0"}, "reason": "target_unreadable",
         "message": "missing local blob 1234567890ab"},
        {"intent": {"door": "update_replace", "target_ref": "tag"}, "reason": "missing_constitution"}]}
    (tmp_path / store_switch.PROGRESS_REL).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / store_switch.PROGRESS_REL).write_text(json.dumps(progress), encoding="utf-8")
    store_switch.report_outcomes(tmp_path, 7)
    (free, free_kw), (typed, typed_kw), (unreadable, unreadable_kw), (invalid, invalid_kw) = sent
    assert "BIBLE.md" in invalid and "step" not in invalid_kw["progress_meta"]["notice"]
    assert free == "Automatic rollback did not happen. The app is running the current version."
    assert "step" not in free_kw["progress_meta"]["notice"]
    assert free_kw["progress_meta"]["notice"]["details"].endswith(": the export failed twice and was abandoned")
    assert typed == "Rollback did not happen: the export failed twice and was abandoned. The app is running the current version."
    assert typed_kw["progress_meta"]["notice"]["step"] == "press_again"
    notice = unreadable_kw["progress_meta"]["notice"]
    assert "could not read the selected version" in unreadable and notice["step"] == "press_again"
    assert "missing local blob 1234567890ab" in notice["details"] and "1234567890ab" not in unreadable
    assert "target_unreadable" not in unreadable and unreadable in host_notice.legacy_fixed_sources()


def test_a_switch_failure_names_its_own_record_which_the_next_switch_never_overwrites(tmp_path, monkeypatch):
    """RVD4 21: Git's multiline output is cut to its headline and the address of this failure's own outcome record, never
    the shared receipt the next switch rewrites; after the next switch fails too, that record still holds the whole text."""
    from ouroboros import store_switch
    from supervisor import message_bus as bus

    sent, stamps = [], iter(["2026-11-22T10:00:00.000001+00:00", "reported", "2026-11-22T11:00:00.000002+00:00"])
    monkeypatch.setattr(bus, "send_with_budget", lambda chat, text, **kw: sent.append(kw))
    monkeypatch.setattr(store_switch, "utc_now_iso", lambda: next(stamps))
    intent = {"door": "ui_rollback", "target_ref": "v7.6.0", "target_sha": "a" * 40, "requested_at": "first"}
    first = "error: Your local changes would be overwritten by checkout:\n\tweb/app.js\nAborting"
    store_switch._progress(tmp_path, "switch_failed", intent=intent, message=first)
    store_switch.report_outcomes(tmp_path, 7)
    details = sent[0]["progress_meta"]["notice"]["details"]
    assert details.startswith("Rollback to v7.6.0: error: Your local changes would be overwritten by checkout:")
    assert f"{store_switch.PROGRESS_REL}, outcome at 2026-11-22T10:00:00.000001+00:00" in details
    assert str(store_switch.RECEIPT_REL) not in details
    (tmp_path / store_switch.RECEIPT_REL).write_text(json.dumps({"intent": {**intent, "requested_at": "next"}}), encoding="utf-8")
    store_switch._progress(tmp_path, "switch_failed", intent={**intent, "requested_at": "next"}, message="fatal: other\nmore")
    outcomes = json.loads((tmp_path / store_switch.PROGRESS_REL).read_text(encoding="utf-8"))["outcomes"]
    assert [row["message"] for row in outcomes if f"outcome at {row['at']}" in details] == [first]


def test_an_agent_rollback_is_worded_from_its_deferral_and_restart_facts(monkeypatch):
    """RV4 20: a deferred switch only recorded its intent; a restart that could not be requested says so, with Restart."""
    from ouroboros.gateway import control
    from supervisor import events_runtime_controls

    sent = []
    ctx = SimpleNamespace(request_restart=lambda: None, load_state=lambda: {"owner_chat_id": 7},
                          send_with_budget=lambda chat, text, **kw: sent.append((text, kw)))
    monkeypatch.setattr(events_runtime_controls.threading, "Thread", lambda target, **_k: SimpleNamespace(start=target))
    monkeypatch.setattr(control, "rollback_through_door", lambda *_a, **_k: (200, {
        "status": "restart_required", "message": "recorded", "restarting": False, "switch_deferred": True}))
    events_runtime_controls._handle_rollback_request({"target": "abc123def4567890"}, ctx)
    [(text, kw)] = sent
    assert text.startswith("Ouroboros recorded a rollback at its own request") and "could not be requested" in text
    assert kw["progress_meta"]["notice"]["step"] == "restart"


def test_the_duplicate_job_and_a_clipped_progress_row_keep_their_evidence(monkeypatch):
    """RV4 22: the original job's id is the pointer notice's detail; a summary cut at its cap names its whole row."""
    from ouroboros import skill_lifecycle_queue as queue
    from ouroboros.memory import Memory
    from supervisor import message_bus as bus

    sent = []
    monkeypatch.setattr(bus, "send_with_budget", lambda chat, text, **kw: sent.append((chat, text, kw)))
    job = lambda chat, jid: SimpleNamespace(kind="install", target="alpha", status="running", id=jid, chat_id=chat,
                                            group_id="", task_id="", root_task_id="", origin_task_id="",
                                            origin_root_task_id="", presentation_owner_task_id="", source="")
    monkeypatch.setattr(queue, "_effective_chat_id", lambda j: j.chat_id)
    queue._notify_duplicate_pointer(job(2, "job-new"), job(1, "job-original"))
    [(_chat, text, kw)] = sent
    assert "job-original" not in text and kw["progress_meta"]["notice"]["details"] == "job job-original"
    long = {"text": "x" * 790, "ts": "2026-11-22T10:00:00Z", "history_id": "progress:42",
            **host_notice.fields("skill_failed", details="ENOENT: no such file")}
    assert Memory.summarize_progress(SimpleNamespace(), [long]).endswith("[whole row: progress:42]")


def test_the_offer_memory_is_bounded(monkeypatch, tmp_path):
    """RV4 23: a process remembers a bounded number of offered phrases per language."""
    host_notice._MISSES.clear()
    monkeypatch.setattr(host_notice, "_MISSES_CAP", 3)
    import ouroboros.i18n_memory as memory
    monkeypatch.setattr(memory, "record_missing", lambda *_a, **_k: {"accepted": 1})
    import ouroboros.ui_translation as ui_translation
    monkeypatch.setattr(ui_translation, "on_language_event", lambda *_a, **_k: None)
    for index in range(7):
        host_notice._offer_misses({f"phrase {index}": f"phrase {index}"}, tmp_path, "ru", 0,
                                  host_template=True)
    assert len(host_notice._MISSES[(str(tmp_path), "ru")][1]) <= 3


def test_manual_actions_are_typed_steps_and_an_objective_is_never_the_phrase(monkeypatch, tmp_path):
    """RV4 11: a supported manual action is a step from the closed table; the evolution objective is its own detail."""
    from ouroboros import review_overrides, skill_review_runner
    from supervisor import evolution_lifecycle, message_bus as bus, state

    sent = []
    monkeypatch.setattr(bus, "send_with_budget", lambda chat, text, **kw: sent.append((text, kw)))
    monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": 7})
    monkeypatch.setattr(review_overrides, "landed_outcome", lambda *_a: False)
    campaign = {"objective": "Cut the cold start\nby half"}
    evolution_lifecycle.notify_owner_cycle_outcome(campaign, {"cycle_outcome": "absorbed", "commit_sha": "c" * 40})
    evolution_lifecycle.notify_owner_cycle_outcome(campaign, {"cycle_outcome": "abandoned", "abandoned_reason": "red tests"})
    (absorbed, kept), (abandoned, gone) = sent
    assert "Cut the cold start" not in absorbed + abandoned and "\n" not in absorbed + abandoned
    assert "Reply if" not in absorbed and kept["progress_meta"]["notice"]["step"] == "reply_to_revert"
    assert all("objective: Cut the cold start" in kw["progress_meta"]["notice"]["details"] for kw in (kept, gone))
    rows = []
    monkeypatch.setattr(skill_review_runner.dialogue_store, "append_quietly", lambda root, stream, row: rows.append(row))
    skill_review_runner._append_interrupted_review_progress(tmp_path, "alpha", {"job_id": "j1"}, ts="2026-11-22T10:00:00Z")
    [row] = rows
    assert row["notice"]["step"] == "review_again" and row["notice"]["values"] == {"skill": "alpha"}


def test_a_call_that_could_not_start_names_its_step_and_the_mind_reads_its_numbers():
    """A call refused for lack of room sends the owner to the Calls settings (a translated step), and the mind reads that
    step and the refusal's Details beside the phrase on its next turn in the room."""
    from ouroboros.contracts.realtime import RouteFacts
    from ouroboros.realtime_setup import capacity_notice
    from ouroboros.ui_translation import _core_catalogs

    assert "open_calls" in host_notice.STEPS
    assert _core_catalogs()["notice.step"][0]["open_calls"] == host_notice.STEPS["open_calls"]
    facts = RouteFacts(85_000, None, 8_000, "estimator", "documented window", "2026-11-26")
    said = capacity_notice("voice-test", facts, stage="session_candidate", need=90_123, measured=True,
                           reserve=8_000, window=85_000)
    row = {"role": "system", "text": said["text"], "notice": said["notice"]}
    read = dialogue_text(row)
    assert read.startswith(said["text"]) and f"[Step: {host_notice.STEPS['open_calls']}]" in read
    for fact in ("85,000", "8,000", "77,000", "90,123", "characters / 4", "documented window", "2026-11-26"):
        assert fact in read, fact
    assert said["notice"]["values"] == {"engine": "voice-test", "need": "90,123", "takes": "77,000"}


def test_a_refused_calls_window_line_credits_the_catalogue_only_for_its_own_number():
    """When the window in effect differs from the catalogue's declaration (an accepted input raised it), Details name
    both numbers and credit the catalogue's source and date to its own declaration; an equal window reads as one."""
    from ouroboros.contracts.realtime import RouteFacts
    from ouroboros.realtime_setup import capacity_notice

    facts = RouteFacts(133_554, 150_000, 10_000, "provider", "catalogue declaration", "2026-10-20")
    window_line = lambda said: next(line for line in said["notice"]["details"].splitlines() if line.startswith("Window"))
    raised = window_line(capacity_notice("Voice", facts, stage="session_candidate", need=170_000, measured=True,
                                         reserve=10_000, window=168_000))
    assert "168,000" in raised and "133,554" in raised
    assert raised.index("133,554") < raised.index("catalogue declaration")  # the credit follows its own number
    assert raised.index("168,000") < raised.index("133,554")
    equal = window_line(capacity_notice("Voice", facts, stage="session_candidate", need=170_000, measured=True,
                                        reserve=10_000, window=133_554))
    assert equal.count("133,554") == 1 and "catalogue declaration" in equal and "2026-10-20" in equal
    # The window is the catalogue's declared count; what is estimated on a provider route is the room's need (Opus N2).
    need_line = lambda said: next(line for line in said["notice"]["details"].splitlines() if line.startswith("Input"))
    provider = capacity_notice("Voice", facts, stage="session_candidate", need=170_000, measured=True, reserve=10_000,
                               window=133_554)
    assert "estimate" not in window_line(provider) and "provider's units" in window_line(provider)
    assert "estimate" in need_line(provider)


def test_a_window_no_catalogue_declared_is_credited_to_its_own_source_never_to_the_catalogue():
    """Both directions (Astra REV2 4.3): a custom adapter that declares no window refuses on a limit a recorded
    refusal supplied; Details credit that number to the refusal with its date, say the catalogue declares none and
    print neither the catalogue's source nor its date. Without the limit's record the source is said to be
    unrecorded, still not the catalogue's. A window equal to the catalogue's declaration keeps the catalogue's credit."""
    from ouroboros.contracts.realtime import RouteFacts
    from ouroboros.realtime_setup import capacity_notice

    window_line = lambda said: next(line for line in said["notice"]["details"].splitlines() if line.startswith("Window"))
    bare = RouteFacts(None, None, 10_000, "estimator", "No published window", "2026-10-21")
    refused = {"tokens": 80_000, "kind": "total", "source": "refusal", "observed_at": "2026-11-25T10:02:00+00:00",
               "basis": "anchored_estimate"}
    line = window_line(capacity_notice("Voice", bare, stage="session_candidate", need=90_000, measured=True,
                                       reserve=10_000, window=80_000, limit=refused))
    assert "80,000" in line and "source: refusal" in line and "2026-11-25 10:02" in line
    assert "derived from a refusal that stated no number" in line and "declares no window" in line
    assert "No published window" not in line and "2026-10-21" not in line
    unrecorded = window_line(capacity_notice("Voice", bare, stage="task_preparation", need=90_000, measured=False,
                                             reserve=10_000, window=80_000))
    assert "not recorded with this refusal" in unrecorded and "No published window" not in unrecorded
    declared = RouteFacts(80_000, None, 10_000, "estimator", "retention probes", "2026-10-21")
    equal = window_line(capacity_notice("Voice", declared, stage="session_candidate", need=90_000, measured=True,
                                        reserve=10_000, window=80_000, limit=refused))
    assert "retention probes" in equal and "2026-10-21" in equal and "refusal" not in equal and equal.count("80,000") == 1


def test_an_unmeasured_call_refusal_lists_its_parts_and_does_not_call_them_the_fixed_part_alone():
    from ouroboros.contracts.realtime import RouteFacts
    from ouroboros.realtime_setup import capacity_notice

    facts = RouteFacts(80_000, None, 10_000, "estimator", "catalogue", "2026-10-21")
    said = capacity_notice("Voice", facts, stage="task_preparation", need=94_000, measured=False, reserve=10_000,
                           window=80_000, parts=(("marks", 37_935), ("identity", 20_000)), model="voice-1")
    details = said["notice"]["details"]
    assert "marks 37,935" in details and "identity 20,000" in details and "at least 94,000" in details
    assert "fixed part alone" not in details and "voice-1" in details and "voice-1" not in said["text"]


@pytest.mark.parametrize("limit", ["user_setting total", "accepted input"])
def test_a_capacity_notice_credits_its_window_in_a_persons_words(limit):
    """pr2rev1 G18: Details name a window's source as a person reads it (one table, shared with
    ``context_view_facts.window_projection``), never its raw key, and say whether the number is an input limit (the
    window is that input plus the reserve) or a total; a window the catalogue declares credits the catalogue."""
    from ouroboros.context_view_facts import window_projection
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.contracts.realtime import RouteFacts
    from ouroboros.realtime_setup import capacity_notice

    stated = (WindowLimit(64_000, "total", "user_setting", observed_at="2026-11-26T10:00") if limit == "user_setting total"
              else WindowLimit(120_000, "input", "accepted", observed_at="2026-11-26T11:00"))
    record = WindowRecord("fixture", **{stated.kind: stated}, reserve=10_000)
    window = record.total_equivalent

    def line(declared):
        notice = capacity_notice("Grok", RouteFacts(declared, None, 10_000, "estimator", "catalogue", "2026-11-26"),
                                 stage="task_preparation", need=window + 1, measured=False, reserve=10_000, window=window,
                                 limit=window_projection(record))
        return next(row for row in notice["notice"]["details"].splitlines() if row.startswith("Window:"))
    credited = line(80_000)
    assert stated.source not in credited.replace("an accepted request", "")
    if limit == "user_setting total":
        assert "(a total; source: set in Settings; observed: 2026-11-26 10:00); the catalogue declares 80,000" in credited
    else:
        assert "(an input limit of 120,000 plus the reserve; source: an accepted request of that size; observed: 2026-11-26 11:00)" in credited
    assert line(window).endswith("source: catalogue; observed: 2026-11-26.")  # the catalogue's own number: its own credit
