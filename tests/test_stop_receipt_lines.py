"""A Stop's receipt (``cancel_receipt``) is one host notice of typed lines (DESIGN principle 7).

The row keeps exactly the English the builder always wrote (pictographs, outcomes, the earlier-attempt sentence after
the fallback identity, sampling notes, the unknown files fact); its clauses say themselves in the reader's language
from closed producers only, and the agent's own words stay as written in every language: never a dictionary key, never
an offer to the translator, never replaced by an imported entry keyed by the whole text. Every fixture is synthetic.
"""
from __future__ import annotations

import itertools
import json
import pathlib
import re

import pytest

from ouroboros import host_notice
from ouroboros import i18n_memory as memory
from ouroboros.project_dialogue import TASK_CAUSE_PHRASES
from supervisor import terminal_delivery as td
from supervisor.cancel_publication import CANCEL_SOURCE_PHRASES

TID = "stop-fixture-7"
KNOWN_CAUSE = next(iter(TASK_CAUSE_PHRASES))
RESTORE = f"stopped. {CANCEL_SOURCE_PHRASES['snapshot_restore']}"
PREVIEW = "Synthetic draft line one.\n\nSynthetic draft: second paragraph with `code` and a {brace}."
PRESERVED = "/synthetic/drive/task_results/stop-fixture-7.salvage.md"
RUNS = ["run-1", "invocation:start-2", "patch:run-3"]
UNKNOWN_RUN = td.RUN_STATE_UNKNOWN_PREFIX + ":audit failed"


# --- the English before this change (a19caf73), for byte parity -------------------------------------------------

def _legacy_note(preserved_path, omitted, completed):
    if completed:
        return (f"[{omitted} chars omitted from this preview; the full answer is in the task result]"
                if omitted else "[nothing omitted; this is the completed answer]")
    omitted_text = (f"{omitted} chars omitted from this preview" if omitted
                    else "nothing omitted — this is the whole salvaged text")
    if not str(preserved_path or "").strip():
        return (f"[{omitted_text}; NO durable full copy was preserved for this task "
                "(preservation did not run or found nothing)]")
    return f"[{omitted_text}; the full copy and technical details are in the task's details panel]"


def _legacy_files(fact):
    state, count = str(fact.get("state") or "unknown"), int(fact.get("count") or 0)
    noun = "store" if len(fact.get("stores") or []) <= 1 else "stores"
    if state == "positive":
        return f"Files rescued: {count} listed in the task's artifact {noun} (hashes not computed)."
    if state == "zero":
        return f"Files rescued: none — listing the task's artifact {noun} found no files (hashes not computed)."
    seen = f"; {count} listed before the failure" if count else ""
    return f"Files rescued: unknown — a task artifact store could not be listed{seen} (hashes not computed)."


def _legacy(tid, outcome, code, *, settled, preview, omitted, preserved, kept, body, children, files, gap, runs):
    """(text, fallback id) exactly as the pre-notice builder composed them from the same facts."""
    if code and not str(outcome or "").strip():
        outcome = f"stopped by the supervisor. {TASK_CAUSE_PHRASES.get(code, code)}"
    outcome_text = str(outcome or "stopped")
    descendants = f" {len(children)} descendant task(s) were settled with it." if children else ""
    completed = str(settled or "").strip().lower() == "completed"
    if completed:
        preserved = ""
        lines = [f"✅ Task {tid} {outcome_text}." + (" Its completed result is preserved below." if preview else "")
                 + descendants]
    else:
        lines = [f"⚠️ Task {tid} was {outcome_text}." + (
            " Below is the last persisted intermediate model message, preserved WITHOUT review (salvaged "
            "best-effort; NOT a final answer)." if preview else "") + descendants]
    lines += ["", preview, "", _legacy_note(preserved, omitted, completed)] if preview else [
        "", "(its output stays in the task details)" if kept and body else "(no salvageable agent output was found for this task)"]
    disclosure = ["", _legacy_files(files)]
    if gap:
        disclosure += ["", "Some saved task records could not be read; this summary may be incomplete."]
    if runs:
        unknown = [str(rid) for rid in runs if str(rid).startswith(td.RUN_STATE_UNKNOWN_PREFIX)]
        named = [str(rid) for rid in runs if not str(rid).startswith(td.RUN_STATE_UNKNOWN_PREFIX)]
        if named:
            disclosure += ["", "⚠️ DELEGATED RUNS NOT RECONCILED: the teardown left " + ", ".join(named)
                           + " open. A run may keep working and changing the workspace until the custody sweep "
                           "settles it; an `invocation:` item is a start no run answered, its outcome unknown; "
                           "a `patch:` item is a run whose patch awaits its decision."]
        if unknown:
            disclosure += ["", "⚠️ DELEGATED RUN STATE UNKNOWN: the teardown audit itself failed "
                           f"({', '.join(unknown)}), so whether this task holds live delegated "
                           "runs could not be determined. Periodic reconciliation will settle any that are still open."]
    did = td.delivery_id_for(tid, "\n".join(lines))
    if preview and not completed:
        lines[0] += " This saved task text may come from an earlier attempt."
    return "\n".join(lines + disclosure), did


# --- the builder over pinned facts ----------------------------------------------------------------------------------

def _builder(root, monkeypatch):
    """``build(...)`` runs the real builder with its filesystem facts pinned: the salvage sample, the files fact, the
    report-run geometry and the episode id; no lineage read, no persistence, no Wrap up fields."""
    import ouroboros.owner_stop_receipt as owner_stop_receipt

    facts = {}
    monkeypatch.setattr(td, "send_address", lambda *_a, **_k: 7)
    monkeypatch.setattr(td, "_persist_cancel_receipt", lambda *_a, **_k: None)
    monkeypatch.setattr(td, "_stop_episode_delivery_id", lambda *_a, **_k: "")
    monkeypatch.setattr(td, "artifact_store_roots", lambda *_a, **_k: [])
    monkeypatch.setattr(td, "rescued_files_fact", lambda *_a, **_k: facts["files"])
    monkeypatch.setattr(td, "schedule_report_run", lambda *_a, **_k: facts["kept"])
    monkeypatch.setattr(td, "salvage_preview", lambda text: (facts["preview"], facts["omitted"]) if text else ("", 0))
    monkeypatch.setattr(owner_stop_receipt, "terminal_event_fields", lambda *_a, **_k: {})

    def build(outcome="stopped", code="", *, settled="cancelled", preview="", omitted=0, preserved="", kept=False,
              body="", children=(), files=None, gap="", runs=()):
        facts.update(preview=preview, omitted=omitted, kept=kept,
                     files=files or {"state": "zero", "count": 0, "stores": ["a"]})
        event = td.build_unreviewed_salvage_event(
            root, {"chat_id": 7}, TID, outcome=outcome, reason_code=code, salvaged_text=body,
            preserved_path=preserved, children=[{"id": f"c{i}"} for i in range(len(children))] or None,
            membership_gap=gap, unreconciled_runs=list(runs) or None, settled_status=settled)
        legacy = _legacy(TID, outcome, code, settled=settled, preview=preview, omitted=omitted, preserved=preserved,
                         kept=kept, body=body, children=list(children), files=facts["files"], gap=gap, runs=list(runs))
        return event, legacy

    return build


@pytest.fixture
def receipt(tmp_path, monkeypatch):
    return _builder(tmp_path, monkeypatch)


OUTCOMES = [  # (outcome, reason_code, settled_status): every closed producer family, then outcomes outside them
    ("stopped", "", "cancelled"),
    (RESTORE, "", "cancelled"),
    ("", KNOWN_CAUSE, "cancelled"),
    ("", "unlisted_supervisor_cause", "cancelled"),
    ("already settled as failed before the stop (result preserved)", "", "Failed "),
    ("already settled as stopped before the stop (result preserved)", "", "failed"),
    ("completed before the stop (result preserved)", "", "completed"),
    ("cancelled by Stop now", "", "cancelled"),
    ("finished early", "", "completed"),
]
SAMPLES = [  # (preview, omitted, preserved path, kept, body)
    ("", 0, "", False, ""),
    ("", 0, "", True, "kept report words"),
    (PREVIEW, 0, "", False, PREVIEW),
    (PREVIEW, 4321, PRESERVED, False, PREVIEW + " tail"),
]
FILES = [
    {"state": "positive", "count": 1, "stores": ["a"]},
    {"state": "positive", "count": 3, "stores": ["a", "b"]},
    {"state": "zero", "count": 0, "stores": ["a", "b"]},
    {"state": "unknown", "count": 2, "stores": ["a"]},
    {"state": "unknown", "count": 0, "stores": []},
]
DISCLOSURES = [("", ()), ("gap", tuple(RUNS)), ("", (UNKNOWN_RUN,)), ("gap", (*RUNS, UNKNOWN_RUN))]


def test_every_receipt_keeps_its_exact_english_identity_and_one_notice(receipt):
    """Byte parity with the pre-notice builder over every closed outcome family and every sampling, files and
    disclosure variant, including the fallback id taken before the earlier-attempt sentence is appended."""
    seen_forms = set()
    # The lead and sample interact. Disclosure is appended after the fallback ID is computed: check it with each
    # file state on both a completed result and an unreviewed sample with omitted text.
    cases = itertools.chain(
        itertools.product(OUTCOMES, SAMPLES, FILES[2:3], DISCLOSURES[:1], ((),)),
        itertools.product((OUTCOMES[1], OUTCOMES[5]), SAMPLES[-1:], FILES, DISCLOSURES, (("x", "y"),)),
    )
    for (outcome, code, settled), (preview, omitted, preserved, kept, body), files, (gap, runs), children in cases:
        event, (text, did) = receipt(outcome, code, settled=settled, preview=preview, omitted=omitted,
                                     preserved=preserved, kept=kept, body=body, children=children, files=files,
                                     gap=gap, runs=runs)
        case = (outcome, code, settled, omitted, kept, files, gap, runs, children)
        assert event["text"] == text, case
        assert event["delivery_id"] == did, case
        assert (event["role"], event["system_type"]) == ("system", "cancel_receipt")
        notice = event["progress_meta"]["notice"]
        assert set(event["progress_meta"]) == {"notice"} and set(notice) == {"lines"}, case
        assert host_notice.lines_text(notice["lines"]) == text, case
        assert host_notice.stored(event["progress_meta"]) == {}, "the canonical row is generation-compatible"
        assert host_notice.view(_row(event), lang="en") == {"notice": notice}
        if preview:
            assert notice["lines"][2] == PREVIEW and PREVIEW in text, "the agent's words are one literal line"
        clauses = [part for line in notice["lines"] if isinstance(line, list) for part in line]
        for part in clauses:
            assert TID not in part["template"] and "Synthetic" not in part["template"], part
            assert not any(run in part["template"] for run in (*RUNS, UNKNOWN_RUN)), part
        assert PRESERVED not in text and PRESERVED not in repr(notice), "no path reaches chat"
        first = notice["lines"][0]
        seen_forms.add(first[1]["template"] if first[0]["template"] in ("⚠️", "✅") else first[0]["template"])
    assert {"Task {task} was stopped.", "Task {task} was stopped by the supervisor.",
            "Task {task} was already settled as {status} before the stop (result preserved).",
            "Task {task} completed before the stop (result preserved).", "{lead}"} <= seen_forms


def test_only_closed_producers_type_the_outcome_and_anything_else_stays_one_literal_sentence(receipt):
    stopped, _ = receipt("stopped")
    first = stopped["progress_meta"]["notice"]["lines"][0]
    assert [part["template"] for part in first] == ["⚠️", "Task {task} was stopped."]
    assert first[1]["values"] == {"task": TID}
    restore, _ = receipt(RESTORE)
    cause = restore["progress_meta"]["notice"]["lines"][0][2]
    assert cause == {"template": "{cause}.", "values": {"cause": CANCEL_SOURCE_PHRASES["snapshot_restore"]},
                     "terms": {"cause": {"text": CANCEL_SOURCE_PHRASES["snapshot_restore"],
                                         "code": "cancel.source.snapshot_restore"}}}
    supervisor, _ = receipt("", KNOWN_CAUSE)
    said = supervisor["progress_meta"]["notice"]["lines"][0][2]
    assert said["terms"] == {"cause": {"text": TASK_CAUSE_PHRASES[KNOWN_CAUSE], "code": f"task.cause.{KNOWN_CAUSE}"}}
    assert supervisor["reason_code"] == KNOWN_CAUSE
    unlisted, _ = receipt("", "unlisted_supervisor_cause")
    raw = unlisted["progress_meta"]["notice"]["lines"][0][2]
    assert raw == {"template": "{cause}.", "values": {"cause": "unlisted_supervisor_cause"}}, "a raw code is no term"
    for word, code in (("failed", "error"), ("stopped", "cancelled")):  # a failed lifecycle, by the word its card says
        settled, _ = receipt(f"already settled as {word} before the stop (result preserved)", settled="Failed ")
        status = settled["progress_meta"]["notice"]["lines"][0][1]
        assert status["terms"] == {"status": {"text": word.capitalize(), "code": f"task.headline.{code}"}}
        assert status["values"]["status"] == word
    unknown, _ = receipt("already settled as future_status before the stop (result preserved)", settled="future_status")
    unknown_status = unknown["progress_meta"]["notice"]["lines"][0][1]
    assert "terms" not in unknown_status and unknown_status["values"]["status"] == "future_status"
    for outcome, settled in (("cancelled by Stop now", "cancelled"), ("finished early", "completed"),
                             ("already settled as failed before the stop (result preserved)", "cancelled")):
        event, (text, _did) = receipt(outcome, settled=settled)
        lead = event["progress_meta"]["notice"]["lines"][0]
        mark, sentence = text.split("\n")[0].split(" ", 1)
        assert lead == [host_notice.clause(mark), host_notice.clause("{lead}", lead=sentence)], (outcome, lead)


def _seed(root: pathlib.Path, tag: str, entries: dict) -> None:
    memory.update_memory(root, tag, lambda doc: (memory.apply_generated(doc, entries, model="test"), doc)[1], create=True)


RU = {
    "Task {task} was stopped by the supervisor.": {"text": "Задачу {task} остановил супервизор."},
    f"code:task.cause.{KNOWN_CAUSE}": {"text": "Причина по-русски"},
    "{cause}.": {"text": "{cause}."},
    ("Below is the last persisted intermediate model message, preserved WITHOUT review (salvaged best-effort; NOT a "
     "final answer)."): {"text": "Ниже — последнее промежуточное сообщение без проверки."},
    "{n} descendant task(s) were settled with it.": {"text": "Вместе с ней завершено подзадач: {n}."},
    "This saved task text may come from an earlier attempt.": {"text": "Этот текст мог остаться от прошлой попытки."},
    ("[{n} chars omitted from this preview; the full copy and technical details are in the task's details panel]"):
        {"text": "[в превью опущено символов: {n}; полная копия — в деталях задачи]"},
    "Files rescued: {n} listed in the task's artifact store (hashes not computed).":
        {"text": "Спасено файлов: {n} (хеши не считались)."},
}


def _row(event):
    return {"text": event["text"], "role": "system", "system_type": "cancel_receipt",
            "notice": event["progress_meta"]["notice"]}


def test_the_receipt_says_its_clauses_in_the_reader_language_and_the_agent_words_as_written(receipt, tmp_path):
    event, _ = receipt("", KNOWN_CAUSE, preview=PREVIEW, omitted=12, preserved=PRESERVED, body=PREVIEW + "!",
                       children=("a", "b"), files={"state": "positive", "count": 2, "stores": ["a"]})
    row = _row(event)
    assert host_notice.notice_line(row, "en", drive_root=tmp_path) == event["text"]
    _seed(tmp_path, "ru", RU)
    said = host_notice.notice_line(row, "ru", drive_root=tmp_path)
    assert said.split("\n") == [
        "⚠️ Задачу stop-fixture-7 остановил супервизор. Причина по-русски. Ниже — последнее промежуточное сообщение "
        "без проверки. Вместе с ней завершено подзадач: 2. Этот текст мог остаться от прошлой попытки.",
        "", *PREVIEW.split("\n"), "", "[в превью опущено символов: 12; полная копия — в деталях задачи]",
        "", "Спасено файлов: 2 (хеши не считались)."]
    assert host_notice.line_parts(row, "ru", drive_root=tmp_path) == (said, "")
    assert host_notice.with_instruction(row, said) == said, "no instruction rides a receipt"


def test_one_unsaid_clause_or_a_changed_row_keeps_the_whole_english(receipt, tmp_path):
    event, _ = receipt("", KNOWN_CAUSE, preview=PREVIEW, omitted=12, preserved=PRESERVED, body=PREVIEW + "!",
                       children=("a", "b"), files={"state": "positive", "count": 2, "stores": ["a"]})
    _seed(tmp_path, "ru", {key: value for key, value in RU.items() if not key.startswith("Files rescued")})
    row = _row(event)
    assert host_notice.notice_line(row, "ru", drive_root=tmp_path) == event["text"]
    _seed(tmp_path, "ru", RU)
    edited = {**row, "text": event["text"] + " "}
    assert host_notice.notice_line(edited, "ru", drive_root=tmp_path) == edited["text"], "words not its lines stand"
    assert host_notice.view(edited, lang="ru", drive_root=tmp_path) == {}
    broken = {**row, "notice": {"lines": [*row["notice"]["lines"], [{"template": "{"}]]}}
    assert host_notice.stored(broken) == {} and host_notice.view(broken, lang="ru", drive_root=tmp_path) == {}
    assert host_notice.line_parts(broken, "ru", drive_root=tmp_path) == (event["text"], "")
    assert host_notice.lines_fields("cancel_receipt", [[{"values": {}}]]) == {}, "a malformed line leaves no notice"


def test_an_imported_entry_keyed_by_the_whole_receipt_or_the_preview_never_replaces_the_agent_words(receipt, tmp_path):
    """The negative control for a mixed key: the dictionary holds the receipt's whole English and the agent's preview
    as pinned keys; the server and the window still say the agent's words as written."""
    event, _ = receipt("", KNOWN_CAUSE, preview=PREVIEW, omitted=12, preserved=PRESERVED, body=PREVIEW + "!",
                       children=("a", "b"), files={"state": "positive", "count": 2, "stores": ["a"]})
    row = _row(event)

    def pin(doc):
        for key in (event["text"], PREVIEW, *PREVIEW.split("\n")):
            if key.strip():  # an owner's entry keeps its source's placeholders
                slots = " ".join(dict.fromkeys(re.findall(r"\{[A-Za-z_][A-Za-z0-9_]*\}", key)))
                memory.set_owner_entry(doc, memory.key_text(key), {"text": f"SUBSTITUTED {slots}".strip()})
        return doc

    memory.update_memory(tmp_path, "ru", pin, create=True)
    assert host_notice.notice_line(row, "ru", drive_root=tmp_path) == event["text"], "missing clauses: the English"
    _seed(tmp_path, "ru", RU)
    said = host_notice.notice_line(row, "ru", drive_root=tmp_path)
    assert "SUBSTITUTED" not in said and PREVIEW in said
    view = host_notice.view(row, lang="ru", drive_root=tmp_path)["notice"]
    assert set(view) == {"lines"}, "no legacy fields (including code): older hosts and windows keep the stored words"


def test_a_send_offers_only_its_clause_words_never_the_agent_text_or_a_whole_row(receipt, tmp_path, monkeypatch):
    event, _ = receipt("", KNOWN_CAUSE, preview=PREVIEW, omitted=12, preserved=PRESERVED, body=PREVIEW + "!",
                       children=("a",), files={"state": "unknown", "count": 0, "stores": []}, gap="gap",
                       runs=(*RUNS, UNKNOWN_RUN))
    row = _row(event)
    offered = []
    monkeypatch.setattr(memory, "record_missing", lambda root, tag, items, **kw: (
        offered.extend((item["key"], kw.get("host_template")) for item in items), {"accepted": 0, "dropped": 0})[1])
    host_notice._MISSES.clear()
    assert host_notice.view(row, lang="ru", drive_root=tmp_path)["notice"] == row["notice"]
    assert offered == [], "a read offers nothing"
    host_notice.view(row, lang="ru", drive_root=tmp_path, record_misses=True)
    keys = {key for key, _flag in offered}
    templates = {part["template"] for line in row["notice"]["lines"] if isinstance(line, list) for part in line}
    worded = {key for key in templates if any(char.isalpha() for char in key.replace("{task}", "").replace(
        "{n}", "").replace("{runs}", "").replace("{cause}", "").replace("{lead}", ""))}
    assert keys == worded | {f"code:task.cause.{KNOWN_CAUSE}"}, keys ^ (worded | {f"code:task.cause.{KNOWN_CAUSE}"})
    assert all(flag is True for _key, flag in offered)
    assert not {"⚠️", "{cause}.", "{lead}", memory.key_text(event["text"])} & keys
    assert not any("Synthetic" in key or TID in key or "run-1" in key for key in keys)


def test_a_clause_without_words_is_said_as_written_whatever_the_dictionary_holds(receipt, tmp_path):
    """Marks, a sentence outside the closed outcomes (``{lead}``) and a raw supervisor code (``{cause}.``) are never
    looked up: an imported entry for them cannot reword, repeat or prefix them; a closed term still reads its code."""
    def pin(doc):
        for key, text in (("⚠️", "SUBSTITUTED"), ("✅", "SUBSTITUTED"), ("{lead}", "{lead} {lead}"),
                          ("{cause}.", "PREFIX {cause}.")):
            memory.set_owner_entry(doc, key, {"text": text})
        return doc

    memory.update_memory(tmp_path, "ru", pin, create=True)
    _seed(tmp_path, "ru", {**RU, "Task {task} was stopped.": {"text": "Задача {task} остановлена."},
                           "code:cancel.source.snapshot_restore": {"text": "Сервер остановился во время работы"},
                           "(no salvageable agent output was found for this task)": {"text": "(вывода агента нет)"},
                           ("Files rescued: none — listing the task's artifact store found no files (hashes not "
                            "computed)."): {"text": "Файлов не найдено (хеши не считались)."}})
    def lead(event):
        return host_notice.notice_line(_row(event), "ru", drive_root=tmp_path).split("\n")[0]

    loose, _ = receipt("cancelled by Stop now")
    assert lead(loose) == f"⚠️ Task {TID} was cancelled by Stop now."
    raw, _ = receipt("", "unlisted_supervisor_cause")
    assert lead(raw) == f"⚠️ Задачу {TID} остановил супервизор. unlisted_supervisor_cause."
    restore, _ = receipt(RESTORE)
    assert lead(restore) == f"⚠️ Задача {TID} остановлена. Сервер остановился во время работы."
    done, _ = receipt("finished early", settled="completed")
    assert lead(done) == f"✅ Task {TID} finished early."


# --- the browser's cases ------------------------------------------------------------------------------------------
# web/tests/host_notice_text.test.js says these rows as history gives them to the window, from this one dictionary,
# and must say what the server says. Run ``python -m tests.test_stop_receipt_lines`` to regenerate
# web/tests/fixtures/stop_receipt_parity.json after an intended change of the receipt.
PARITY_FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures" / "stop_receipt_parity.json"
PARITY_CAUSE = "budget_exhausted"
PARITY_CASES = (  # name, the builder's facts
    ("said", dict(outcome="", code=PARITY_CAUSE, preview=PREVIEW, omitted=12, preserved=PRESERVED, body=PREVIEW + "!",
                  children=("a", "b"), files={"state": "positive", "count": 2, "stores": ["a"]})),
    ("one_clause_unsaid", dict(outcome="", code=PARITY_CAUSE, preview=PREVIEW, omitted=12, preserved=PRESERVED,
                               body=PREVIEW + "!", files={"state": "unknown", "count": 0, "stores": []})),
    ("raw_cause", dict(outcome="", code="unlisted_supervisor_cause")),
    ("restore", dict(outcome=RESTORE)),
    ("settled", dict(outcome="already settled as failed before the stop (result preserved)", settled="Failed ")),
    ("outside_the_closed_outcomes", dict(outcome="cancelled by Stop now")),
    ("completed", dict(outcome="completed before the stop (result preserved)", settled="completed", preview=PREVIEW,
                       body=PREVIEW)),
    ("disclosures", dict(kept=True, body="kept report words", gap="gap", runs=(*RUNS, UNKNOWN_RUN))),
)
PARITY_SAID = {  # a generated Russian memory, synthetic words
    "Task {task} was stopped.": "Задача {task} остановлена.",
    "Task {task} was stopped by the supervisor.": "Задачу {task} остановил супервизор.",
    "Task {task} completed before the stop (result preserved).": "Задача {task} завершилась до остановки (результат сохранён).",
    "Task {task} was already settled as {status} before the stop (result preserved).":
        "Задача {task} уже была завершена ({status}) до остановки (результат сохранён).",
    f"code:task.cause.{PARITY_CAUSE}": "У задачи кончился бюджет до чистого завершения",
    "code:task.headline.error": "ошибка",
    "code:cancel.source.snapshot_restore": "Сервер остановился, пока эта задача ещё работала",
    ("Below is the last persisted intermediate model message, preserved WITHOUT review (salvaged best-effort; NOT a "
     "final answer)."): "Ниже последнее сохранённое промежуточное сообщение модели, БЕЗ проверки (это НЕ окончательный ответ).",
    "Its completed result is preserved below.": "Её завершённый результат сохранён ниже.",
    "{n} descendant task(s) were settled with it.": "Вместе с ней завершено подзадач: {n}.",
    "This saved task text may come from an earlier attempt.": "Этот сохранённый текст мог остаться от прошлой попытки.",
    "[{n} chars omitted from this preview; the full copy and technical details are in the task's details panel]":
        "[в превью опущено символов: {n}; полная копия и подробности в деталях задачи]",
    "[nothing omitted; this is the completed answer]": "[ничего не опущено; это завершённый ответ]",
    "(its output stays in the task details)": "(её вывод остаётся в деталях задачи)",
    "(no salvageable agent output was found for this task)": "(у этой задачи не нашлось вывода агента)",
    "Files rescued: {n} listed in the task's artifact store (hashes not computed).":
        "Спасено файлов: {n} в хранилище артефактов задачи (хеши не считались).",
    "Files rescued: none — listing the task's artifact store found no files (hashes not computed).":
        "Спасённых файлов нет: в хранилище артефактов задачи ничего не нашлось (хеши не считались).",
    "Some saved task records could not be read; this summary may be incomplete.":
        "Часть сохранённых записей задачи не прочиталась; сводка может быть неполной.",
    ("DELEGATED RUNS NOT RECONCILED: the teardown left {runs} open. A run may keep working and changing the workspace "
     "until the custody sweep settles it; an `invocation:` item is a start no run answered, its outcome unknown; a "
     "`patch:` item is a run whose patch awaits its decision."):
        ("ДЕЛЕГИРОВАННЫЕ ЗАПУСКИ НЕ СВЕРЕНЫ: открытыми остались {runs}. Запуск может работать и менять рабочую папку, "
         "пока сверка его не закроет; пункт `invocation:` это старт без ответа, пункт `patch:` это патч, ждущий решения."),
    ("DELEGATED RUN STATE UNKNOWN: the teardown audit itself failed ({runs}), so whether this task holds live delegated "
     "runs could not be determined. Periodic reconciliation will settle any that are still open."):
        ("СОСТОЯНИЕ ДЕЛЕГИРОВАННЫХ ЗАПУСКОВ НЕИЗВЕСТНО: сама проверка не удалась ({runs}). Периодическая сверка "
         "закроет те, что ещё открыты."),
}
WORDLESS_PINS = {"⚠️": "SUBSTITUTED", "✅": "SUBSTITUTED", "{lead}": "{lead} {lead}", "{cause}.": "PREFIX {cause}."}


def _pin_text(key):
    """An owner's entry keeps its English's placeholders (``set_owner_entry`` checks them)."""
    slots = " ".join(dict.fromkeys(re.findall(r"\{[A-Za-z_][A-Za-z0-9_]*\}", key)))
    return f"SUBSTITUTED {slots}".strip()


def parity_fixture(root, monkeypatch):
    """The browser's cases: each receipt as history gives it, the dictionary both readers read and the server's line.
    The dictionary also pins entries no receipt reader may consult: each row's whole English and the agent's words
    (keyed as an older reader looked a row up), the marks, a sentence as written and a raw code."""
    build = _builder(root, monkeypatch)
    events = [(name, build(**facts)[0]) for name, facts in PARITY_CASES]
    pins = {**WORDLESS_PINS, **{memory.key_text(key): _pin_text(key) for key in (
        PREVIEW, *PREVIEW.split("\n"), *(event["text"] for _name, event in events)) if key.strip()}}

    def seed(doc):
        memory.apply_generated(doc, {key: {"text": text} for key, text in PARITY_SAID.items()}, model="test")
        for key, text in pins.items():
            memory.set_owner_entry(doc, key, {"text": text})
        return doc

    memory.update_memory(root, "ru", seed, create=True)
    cases = []
    for name, event in events:
        row = _row(event)
        notice = host_notice.view(row, lang="ru", drive_root=root)["notice"]
        cases.append({"name": name, "text": event["text"], "notice": notice,
                      "expected": host_notice.notice_line(row, "ru", drive_root=root)})
    return {"_note": "Generated by tests/test_stop_receipt_lines.py (python -m tests.test_stop_receipt_lines): Stop "
                     "receipts from the real builder, the dictionary both readers read and the server's line.",
            "language": "ru",
            "entries": {**{key: {"text": text, "provenance": "generated"} for key, text in PARITY_SAID.items()},
                        **{key: {"text": text, "provenance": "owner"} for key, text in pins.items()}},
            "cases": cases}


def test_the_browsers_receipt_cases_are_this_builders_rows(tmp_path, monkeypatch):
    from ouroboros.gateway.reference_contracts import HostNotice
    from ouroboros.gateway.schema import validate_ingress

    built = parity_fixture(tmp_path, monkeypatch)
    assert json.loads(PARITY_FIXTURE.read_text(encoding="utf-8")) == built, "python -m tests.test_stop_receipt_lines"
    assert PRESERVED not in json.dumps(built, ensure_ascii=False), "no path reaches the window"
    assert validate_ingress({"code": "cancel_receipt", "lines": ["", 7]}, HostNotice), "a line is a string or clauses"
    for case in built["cases"]:
        said, name = case["expected"], case["name"]
        assert not validate_ingress(case["notice"], HostNotice), (name, validate_ingress(case["notice"], HostNotice))
        assert set(case["notice"]) == {"lines"} and not ({"SUBSTITUTED", "PREFIX"} & set(said.split())), name
        assert (said == case["text"]) == (name == "one_clause_unsaid"), (name, said)
        assert (PREVIEW in said) == (PREVIEW in case["text"]), name


if __name__ == "__main__":  # regenerate the browser's cases after an intended change of the receipt
    import tempfile

    with tempfile.TemporaryDirectory() as scratch, pytest.MonkeyPatch.context() as patch:
        PARITY_FIXTURE.write_text(json.dumps(parity_fixture(pathlib.Path(scratch), patch), ensure_ascii=False,
                                             indent=1) + "\n", encoding="utf-8")
