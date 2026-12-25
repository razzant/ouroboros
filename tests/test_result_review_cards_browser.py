"""Result-review cards in the served app (owner, 8 Nov 2026; docs/DESIGN.md "Status marks").

Four delivered answers carry review and objective axes made by the production result-review binder
(``review_result._bind_review_run`` / ``_acceptance`` / ``_finish_pending``) and outcome readers
(``outcomes._review_axis`` / ``_objective_axis``). The author's informed finish over a FAIL and an explicit
finish before the reviewers answered read Done with warnings and say the author's own reason. The author's
acceptance of an earlier approved version and a clean PASS read Done; the earlier one also says which version
was approved. Done with warnings keeps the green mark and says the warning in words, with no recolour. The
check runs at the owner's 1100x750 desktop size in both engines: live in the light theme, then after a reload in
light and in dark; Settings › Permissions explains review in both themes. Screenshots go to
``OUROBOROS_BROWSER_EVIDENCE_OUT``.
"""
import re
from types import SimpleNamespace

import pytest

from tests.settings_browser_helpers import open_settings, setting_row
from tests._shared import producer_evidence_dir
from tests._task_map_shared import pick_on_map
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data  # noqa: F401
from tests.ui_console_errors import PageErrors

pytestmark = [pytest.mark.browser]

LONG_REASON = ("The owner asked for the corrected answer before the evening call; the fix is verified by the focused "
               "tests and by reading the produced file back from its retained copy, and the one remaining finding is "
               "about wording that the answer already explains in its second paragraph.")
PENDING_REASON = ("The owner needs this report for a call that starts now; the reviewers' verdict is read when it "
                  "arrives and any finding goes to the owner as a follow-up.")
EARLIER_REASON = "Only the wording of the summary changed after the approved version."
# The author's decision, by what it went over (project_completion_facts.finish_cause), never its delivery; an older record
# without that fact keeps WITHOUT. Beside it a root card states SENT or UNCONFIRMED (terminal_projection._project_row).
WITHOUT = "Ouroboros chose to finish with this answer without the reviewers' sign-off"
OVER_FAIL = "Ouroboros received the reviewers' FAIL of this answer and chose to finish with it unchanged"
REVISED = ("The reviewers judged an earlier version of this answer; Ouroboros chose to finish with a revised one they did "
           "not review")
BEFORE = "Ouroboros chose to finish before the reviewers' verdict; it is kept when it arrives"
SENT = "Ouroboros sent this exact answer to the task's room"
UNCONFIRMED = "Sending this exact answer to the task's room is not confirmed"
EARLIER = "The reviewers approved an earlier version of this answer; the current version was not re-reviewed."
# name: (headline, words the expanded card says, words it must not say)
CASES = {
    "author-fail": ("Done with warnings", [OVER_FAIL, UNCONFIRMED, LONG_REASON], [EARLIER, SENT, WITHOUT]),
    "author-pending": ("Done with warnings", [BEFORE, UNCONFIRMED, PENDING_REASON], [WITHOUT, OVER_FAIL, SENT]),
    "earlier-pass": ("Done", [EARLIER], [WITHOUT, BEFORE, UNCONFIRMED, SENT]),
    "clean-pass": ("Done", [], [WITHOUT, BEFORE, EARLIER, UNCONFIRMED, SENT]),
}


def _record(name, aggregate, reviewed):
    seat = {"seat_id": "s1", "operation_id": f"op-{name}", "status": "complete",
            "outcome": {"outcome_id": f"out-{name}", "status": "complete"}}
    return {"record_id": f"rec-{name}", "state": "complete", "subject": {"diff_sha": reviewed},
            "verdict": {"aggregate": aggregate, "reason": "", "critical_findings": []}, "rows": [seat]}


def _axes(name):
    """The outcome axes the delivery step writes for each case, through its own producers."""
    from ouroboros.outcomes import _objective_axis, _review_axis
    from ouroboros.tools.review_result import _acceptance, _bind_review_run, _finish_pending

    trace = {}
    ctx = SimpleNamespace(_completion_selected={"rationale": {"author-fail": LONG_REASON, "author-pending": PENDING_REASON,
                                                              "earlier-pass": EARLIER_REASON}.get(name, "")},
                          task_metadata={}, task_id=f"card-{name}")
    if name == "author-pending":
        _finish_pending(ctx, trace, f"rec-{name}", SimpleNamespace(diff_sha="current"))
    elif name == "author-fail":
        record = _record(name, "FAIL", "current")
        _bind_review_run(trace, record, "current", "advisory")["informed_finish"] = _acceptance(ctx, "current", record)
    elif name == "earlier-pass":
        record = _record(name, "PASS", "earlier")
        run = _bind_review_run(trace, record, "current", "advisory", earlier_revision=True)
        run["informed_finish"] = _acceptance(ctx, "current", record)
    else:
        _bind_review_run(trace, _record(name, "PASS", "current"), "current", "advisory")
    review = _review_axis(trace)
    return {"execution": {"status": "ok"}, "review": review, "objective": _objective_axis(review)}


MARK_JS = """(card) => {
    const probe = document.createElement('span');
    document.body.append(probe);
    const ink = (token) => { probe.style.color = `var(${token})`; return getComputedStyle(probe).color; };
    const tokens = { ok: ink('--status-ok-fg'), green: ink('--green') };
    probe.remove();
    const phase = card.querySelector('[data-live-phase]');
    const mark = phase.querySelector('.status-mark');
    return { tokens, tone: phase.dataset.chipTone, hue: mark?.dataset.hue, shape: mark?.dataset.shape,
             color: getComputedStyle(phase).color, markColor: mark ? getComputedStyle(mark).color : '',
             overflow: card.scrollWidth - card.clientWidth };
}"""


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_result_review_cards_say_the_authors_acceptance_in_both_themes(direct_server_with_data, tmp_path, engine):
    from playwright.sync_api import expect, sync_playwright
    from ouroboros import dialogue_store
    from ouroboros.task_results import write_task_result
    from ouroboros.terminal_projection import _project_row
    from supervisor.message_bus import log_chat
    from tests.ui_chat_viewport_smoke import (
        _CAPTURE_TEST_SOCKET, _OBSERVE_STATE_READS, _emit_ws_frame, _wait_socket_open_quiescent,
    )

    fixture = direct_server_with_data
    root = fixture["data_dir"]
    evidence = producer_evidence_dir(tmp_path / "screenshots", "result-review-cards", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    evidence.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            seeded = False
            for theme in ("light", "dark"):
                context = browser.new_context(viewport={"width": 1100, "height": 750}, color_scheme=theme,
                                              reduced_motion="reduce")
                page = context.new_page()
                errors = PageErrors(page, engine)
                page.add_init_script(f"({_CAPTURE_TEST_SOCKET})(); ({_OBSERVE_STATE_READS})();")
                page.goto(fixture["url"], wait_until="domcontentloaded")
                _wait_socket_open_quiescent(page)
                if not seeded:  # the live frames once; the second theme reads the same history back
                    for name in CASES:
                        tid = f"card-{name}"
                        answer = f"The delivered answer for {name}."
                        result = write_task_result(root, tid, "completed", chat_id=1, root_task_id=tid,
                            delegation_role="root", result=answer, terminal_origin="model_final",
                            reason_code="final_message", outcome_axes=_axes(name))
                        unsigned = name in ("author-fail", "author-pending")
                        summary = _project_row(tid, result, {}, {"chat_id": 1}, sent_to=0 if unsigned else None)
                        progress = {"task_id": tid, "chat_id": 1, "content": f"Checking {name}", "ts": summary["ts"],
                                    "narration": True}
                        dialogue_store.append(root, "progress", progress)
                        _emit_ws_frame(page, {**progress, "type": "chat", "role": "assistant", "is_progress": True})
                        log_chat("out", 1, 1, answer, task_id=tid, drive_root=root)
                        _emit_ws_frame(page, {"type": "chat", "role": "assistant", "chat_id": 1, "task_id": tid,
                                             "content": answer})
                        dialogue_store.append(root, "chat", summary)
                        _emit_ws_frame(page, {**summary, "type": "chat", "role": "system",
                                             "system_type": "task_summary", "content": summary["text"]})
                    seeded = True
                visits = ("live", "reloaded") if theme == "light" else ("reloaded",)
                for visit in visits:
                    if visit == "reloaded":
                        page.reload(wait_until="domcontentloaded")
                    for name, (headline, says, never) in CASES.items():
                        card = page.locator(f'.chat-live-card[data-task-id="card-{name}"]')
                        expect(card.locator('[data-live-phase]')).to_have_text(headline, timeout=30000)
                        expect(card).to_have_attribute("data-finished", "1")
                        if card.get_attribute("data-expanded") != "1":
                            card.locator('[data-live-disclosure]').click()
                        for words in says:
                            expect(card).to_contain_text(words)
                        text = card.inner_text()
                        assert not [words for words in never if words in text], (name, text)
                        facts = card.evaluate(MARK_JS)
                        # One outcome family: green dot and ok words for Done and Done with warnings alike.
                        assert (facts["tone"], facts["hue"], facts["shape"]) == ("ok", "ok", "dot"), (name, facts)
                        assert facts["color"] == facts["tokens"]["ok"], (name, facts)
                        assert facts["markColor"] == facts["tokens"]["green"], (name, facts)
                        assert facts["overflow"] <= 1, (name, facts)
                        # Clear of the floating header and composer, which a bottom-edge scroll leaves over it.
                        card.evaluate("el => el.scrollIntoView({block: 'center'})")
                        card.screenshot(path=str(evidence / f"{engine}-{theme}-{visit}-{name}.png"), animations="disabled")
                    page.screenshot(path=str(evidence / f"{engine}-{theme}-{visit}.png"), animations="disabled")
                assert not errors.unexpected(), errors
                context.close()
        finally:
            browser.close()


RECEIPT = "No confirmed check run or result review examined the latest result; other checks may have run."
# name: (independent warning at the end, late verdict, headline after, words the collapsed line never says after)
LATE = {
    "late-pass": ("", "PASS", "Done", BEFORE),
    # Nothing examined the result is a detail: the headline is Done, Details say it and the line stays the work's own
    # (owner, 9 Nov and 24 Dec 2026).
    "late-pass-receipt": ("receipt_absent", "PASS", "Done", RECEIPT),
    "late-fail": ("", "FAIL", "Done with warnings", RECEIPT),
    # A newer state (a custody debt recorded after the late PASS) is shown first; the late frame, published after it,
    # still carries the older revision.
    "late-stale": ("", "PASS", "Done with warnings", BEFORE),
}


def _pending_axes(name, warning):
    """An explicit finish before the reviewers answered (``_finish_pending``), with the warning ``apply_receipt_absent_flag``
    adds when the turn had effects and no host verification."""
    from ouroboros.outcomes import _merge_objective_warning, _objective_axis, _review_axis
    from ouroboros.tools.review_result import _finish_pending

    trace, ctx = {}, SimpleNamespace(_completion_selected={"rationale": PENDING_REASON}, task_metadata={},
                                     task_id=f"card-{name}")
    _finish_pending(ctx, trace, f"rec-{name}", SimpleNamespace(diff_sha="current"))
    review = _review_axis(trace)
    objective = _objective_axis(review)
    if warning:
        _merge_objective_warning(objective, warning)
    return {"execution": {"status": "ok"}, "review": review, "objective": objective}


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_late_pass_repaints_the_open_card_and_its_reload_reads_the_same(direct_server_with_data, tmp_path, monkeypatch,
                                                                         engine):
    """Owner, 8 Nov 2026: Ouroboros finished before its reviewers answered, so each card reads Done with warnings. The
    late verdict then settles: the real resolver (``resolve_pending_result_review``) writes the stored outcome and the
    existing ``review_late_result`` event carries its CURRENT outcome, delivered here as ``bridge.push_log`` frames it
    (``address_task_event``; the route itself: tests/test_log_forwarding.py). The open card repaints only on a PASS of
    exactly the delivered answer and drops only the warning that wait caused: an independent ``receipt_absent`` stays
    as a detail (Done, its sentence in Details and not in the line),
    a late FAIL keeps its warning, a replay changes nothing, a seat's result without an outcome touches no card, a task
    with no card here gets none, and a late outcome older than a newer state the card shows never paints over it, even
    published after it: its revision orders it, not its later ``ts`` (the card's clock; Astra, 10 Nov 2026). A reload
    reads the same outcome and line from the stored row; the ending row stays as written."""
    import datetime
    import json
    import time

    from playwright.sync_api import expect, sync_playwright
    from ouroboros import dialogue_store, review_ledger
    from ouroboros.late_review_marks import resolve_pending_result_review
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.terminal_projection import _project_row, terminal_projection_owed
    from supervisor.log_addressing import address_task_event
    from supervisor.message_bus import log_chat
    from tests.ui_chat_viewport_smoke import (
        _CAPTURE_TEST_SOCKET, _OBSERVE_STATE_READS, _emit_ws_frame, _wait_socket_open_quiescent,
    )

    root = direct_server_with_data["data_dir"]
    evidence = producer_evidence_dir(tmp_path / "screenshots", "result-review-late", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    evidence.mkdir(parents=True, exist_ok=True)
    verdicts = {f"rec-{name}": verdict for name, (_warning, verdict, *_rest) in LATE.items()}
    monkeypatch.setattr(review_ledger, "load_record", lambda _root, record_id: {
        "record_id": record_id, "subject": {"diff_sha": "current"}, "verdict": {"aggregate": verdicts[record_id]},
        "ts": "2026-11-08T23:00:00+00:00"})

    def look(page, name, headline, step):
        card = page.locator(f'.chat-live-card[data-task-id="card-{name}"]')
        expect(card.locator('[data-live-phase]')).to_have_text(headline, timeout=30000)
        card.evaluate("el => el.scrollIntoView({block: 'center'})")
        card.screenshot(path=str(evidence / f"{engine}-{step}-{name}.png"), animations="disabled")
        return card.locator('[data-live-activity]').inner_text()

    def log_frame(page, event):  # what bridge.push_log broadcasts for one addressed event
        addressed = address_task_event(None, root, dict(event))
        _emit_ws_frame(page, {"type": "log", "data": addressed, "chat_id": int(addressed.get("chat_id") or 0)})

    reads = {"open": 0, "at": 0.0}

    def watch_history(page):  # a card that first finishes schedules its own history read (scheduleHistorySync)
        def note(request, step):
            if "/api/chat/history" in request.url:
                reads.update(open=reads["open"] + step, at=time.monotonic())
        page.on("request", lambda request: note(request, 1))
        page.on("requestfinished", lambda request: note(request, -1))
        page.on("requestfailed", lambda request: note(request, -1))

    def settle_history(page):  # those reads land before the scenario's frames, never between them
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and (reads["open"] or time.monotonic() - reads["at"] < 1.5):
            page.wait_for_timeout(250)
        assert not reads["open"], "a history read stayed open"

    lines = {}
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            for theme in ("light", "dark"):
                context = browser.new_context(viewport={"width": 1100, "height": 750}, color_scheme=theme,
                                              reduced_motion="reduce")
                page = context.new_page()
                errors = PageErrors(page, engine)
                page.add_init_script(f"({_CAPTURE_TEST_SOCKET})(); ({_OBSERVE_STATE_READS})();")
                watch_history(page)
                page.goto(direct_server_with_data["url"], wait_until="domcontentloaded")
                _wait_socket_open_quiescent(page)
                if theme == "light":  # the live story once; the dark theme reads it back after the fact
                    for name, (warning, *_rest) in LATE.items():
                        tid, answer = f"card-{name}", f"The delivered answer for {name}."
                        result = write_task_result(root, tid, "completed", chat_id=1, root_task_id=tid,
                            delegation_role="root", result=answer, terminal_origin="model_final",
                            reason_code="final_message", outcome_axes=_pending_axes(name, warning))
                        summary = _project_row(tid, result, {}, {"chat_id": 1})
                        progress = {"task_id": tid, "chat_id": 1, "content": f"Checking {name}", "ts": summary["ts"],
                                    "narration": True}
                        dialogue_store.append(root, "progress", progress)
                        _emit_ws_frame(page, {**progress, "type": "chat", "role": "assistant", "is_progress": True})
                        log_chat("out", 1, 1, answer, task_id=tid, drive_root=root)
                        _emit_ws_frame(page, {"type": "chat", "role": "assistant", "chat_id": 1, "task_id": tid,
                                             "content": answer})
                        dialogue_store.append(root, "chat", summary)
                        _emit_ws_frame(page, {**summary, "type": "chat", "role": "system",
                                             "system_type": "task_summary", "content": summary["text"]})
                    # The server publishes each new ending row itself (its terminal-projection sweep), as at a real
                    # task's end; the late review comes after that, so the scenario waits for it.
                    deadline = time.monotonic() + 120
                    while time.monotonic() < deadline and any(terminal_projection_owed(
                            f"card-{name}", load_task_result(root, f"card-{name}") or {}) for name in LATE):
                        page.wait_for_timeout(500)
                    assert not any(terminal_projection_owed(f"card-{name}", load_task_result(root, f"card-{name}") or {})
                                   for name in LATE), "the server published every ending row"
                    settle_history(page)
                    for name in LATE:
                        assert BEFORE in look(page, name, "Done with warnings", "light-before"), name
                    page.screenshot(path=str(evidence / f"{engine}-light-before.png"), animations="disabled")
                    assert [resolve_pending_result_review(root, f"card-{name}", f"rec-{name}") for name in LATE] == [
                        verdict == "PASS" for _warning, verdict, *_rest in LATE.values()]
                    events = {event["task_id"]: event for event in (
                        json.loads(line) for line in (root / "logs" / "events.jsonl").read_text(encoding="utf-8")
                        .splitlines() if '"review_late_result"' in line)}
                    assert sorted(events) == ["card-late-pass", "card-late-pass-receipt", "card-late-stale"]
                    # A newer durable state of card-late-stale (a custody debt recorded after its late PASS) reaches the
                    # card first, through its existing terminal consumer, one minute after the late event was made.
                    newer = write_task_result(root, "card-late-stale", "completed", delegated_runs_unreconciled=["run-x"])
                    later = (datetime.datetime.fromisoformat(events["card-late-stale"]["ts"])
                             + datetime.timedelta(minutes=1)).isoformat()
                    newer_row = {**_project_row("card-late-stale", newer, {}, {"chat_id": 1}), "ts": later}
                    assert newer_row["outcome_phase"] == "warn" and newer_row["delegated_runs_unreconciled"] == ["run-x"]
                    _emit_ws_frame(page, {**newer_row, "type": "chat", "role": "system", "system_type": "task_summary",
                                         "content": newer_row["text"]})
                    # Its late frame is published after that newer state reached the card, still carrying the older
                    # revision it read: the revision orders it, never this later ts.
                    published = (datetime.datetime.fromisoformat(later) + datetime.timedelta(minutes=1)).isoformat()
                    stale = {**events["card-late-stale"], "ts": published}
                    assert stale["current_outcome"]["revision"] < newer["updated_at"] < later < published
                    seat = {"type": "review_late_result", "task_id": "card-late-fail", "surface": "result",
                            "slot_id": "s1", "status": "complete", "operation_state": "complete"}
                    ghost = {**events["card-late-pass"], "task_id": "card-ghost", "record_id": "rec-ghost"}
                    for event in (*{**events, "card-late-stale": stale}.values(), events["card-late-pass"], seat,
                                  ghost):  # PASS twice: a replay
                        log_frame(page, event)
                    visits = ("light-live", "light-reloaded")
                else:
                    visits = ("dark-reloaded",)
                for step in visits:
                    if step.endswith("reloaded"):
                        page.reload(wait_until="domcontentloaded")
                    for name, (_warning, _verdict, headline, never) in LATE.items():
                        line = look(page, name, headline, step)
                        assert never not in line, (step, name, line)
                        lines.setdefault(name, {})[step] = line
                    if step.endswith("reloaded"):
                        log_frame(page, stale)  # a delayed snapshot must also lose to the revision history just showed
                        assert look(page, "late-stale", "Done with warnings", step + "-delayed") == lines["late-stale"][step]
                    assert page.locator('.chat-live-card[data-task-id="card-ghost"]').count() == 0, step
                    page.screenshot(path=str(evidence / f"{engine}-{step}.png"), animations="disabled")
                    if step.endswith("reloaded"):  # what left the line is one press away
                        receipt = page.locator('.chat-live-card[data-task-id="card-late-pass-receipt"]')
                        receipt.locator("[data-live-disclosure]").click()
                        expect(receipt.locator("[data-live-timeline]")).to_contain_text(RECEIPT)
                assert not errors.unexpected(), errors
                context.close()
        finally:
            browser.close()
    for name, seen in lines.items():  # one current outcome: the live card's line is the line its reloads read
        assert seen["light-live"] == seen["light-reloaded"] == seen["dark-reloaded"], (name, seen)
    assert BEFORE not in lines["late-pass-receipt"]["light-live"] and BEFORE in lines["late-fail"]["light-live"]


CHILD = {"parent_task_id": "card-parent", "root_task_id": "card-parent", "delegation_role": "subagent",
         "subagent_role": "researcher"}


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_late_pass_repaints_a_finished_child_card_through_its_own_terminal_path(direct_server_with_data, tmp_path,
                                                                                 monkeypatch, engine):
    """Astra, 9 Nov 2026: helpers that finished before their reviewers answered read Done with warnings under their
    working parent. The real resolver then writes each stored outcome and the existing ``review_late_result`` event
    carries its CURRENT outcome as ``bridge.push_log`` frames it: a finished child card takes it through the child's
    own terminal path (Done) and keeps its report line. The parent card is untouched, a late frame older than a newer
    child state the card shows never paints over it, a child with no card here gets none, and a reload reads the
    same outcome from the stored rows."""
    import datetime
    import json
    import time

    from playwright.sync_api import expect, sync_playwright
    from ouroboros import dialogue_store, review_ledger
    from ouroboros.late_review_marks import resolve_pending_result_review
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.terminal_projection import terminal_projection_owed
    from supervisor.log_addressing import address_task_event
    from tests.ui_chat_viewport_smoke import (
        _CAPTURE_TEST_SOCKET, _OBSERVE_STATE_READS, _emit_ws_frame, _wait_socket_open_quiescent,
    )

    root = direct_server_with_data["data_dir"]
    evidence = producer_evidence_dir(tmp_path / "screenshots", "result-review-child-late",
                                     env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    evidence.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(review_ledger, "load_record", lambda _root, record_id: {
        "record_id": record_id, "subject": {"diff_sha": "current"}, "verdict": {"aggregate": "PASS"},
        "ts": "2026-11-09T01:00:00+00:00"})
    write_task_result(root, "card-parent", "running", chat_id=1, root_task_id="card-parent", delegation_role="root")

    def stored(row, frame):  # a progress row as ``message_bus`` keeps it, and the frame its live socket carried
        dialogue_store.append(root, "progress", row)
        return {**row, **frame}

    def log_frame(page, event):  # what bridge.push_log broadcasts for one addressed event
        addressed = address_task_event(None, root, dict(event))
        _emit_ws_frame(page, {"type": "log", "data": addressed, "chat_id": int(addressed.get("chat_id") or 0)})

    def phase(page, task_id):
        return page.locator(f'.chat-live-card[data-task-id="{task_id}"] [data-live-phase]').first

    reads = {"open": 0, "at": 0.0}

    def note_history(request, step):  # a card that first finishes schedules its own history read
        if "/api/chat/history" in request.url:
            reads.update(open=reads["open"] + step, at=time.monotonic())

    def settle(page):  # the server's own ending rows and those reads land before the late frames, never between
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and (any(terminal_projection_owed(tid, load_task_result(root, tid) or {})
                                                   for tid in ("card-child", "card-child-stale"))
                                               or reads["open"] or time.monotonic() - reads["at"] < 1.5):
            page.wait_for_timeout(250)
        assert not reads["open"], "a history read stayed open"

    def look(page, step):
        for tid, headline in (("card-child", "Done"), ("card-child-stale", "Done with warnings")):
            pick_on_map(page, tid)  # a helper is read under its root's map once picked there, one plate at a time
            card = page.locator(f'.chat-live-card[data-task-id="{tid}"]')
            expect(card.locator('[data-live-phase]').first).to_have_text(headline, timeout=30000)
            assert f"Report from {tid}" in card.locator('[data-live-activity]').first.inner_text(), (step, tid)
            card.evaluate("el => el.scrollIntoView({block: 'center'})")
            card.screenshot(path=str(evidence / f"{engine}-{step}-{tid}.png"), animations="disabled")
        assert page.locator('.chat-live-card[data-task-id="card-child-ghost"]').count() == 0, step
        page.screenshot(path=str(evidence / f"{engine}-{step}.png"), animations="disabled")

    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            for theme in ("light", "dark"):
                context = browser.new_context(viewport={"width": 1100, "height": 750}, color_scheme=theme,
                                              reduced_motion="reduce")
                page = context.new_page()
                errors = PageErrors(page, engine)
                page.add_init_script(f"({_CAPTURE_TEST_SOCKET})(); ({_OBSERVE_STATE_READS})();")
                page.on("request", lambda request: note_history(request, 1))
                page.on("requestfinished", lambda request: note_history(request, -1))
                page.on("requestfailed", lambda request: note_history(request, -1))
                page.goto(direct_server_with_data["url"], wait_until="domcontentloaded")
                _wait_socket_open_quiescent(page)
                if theme == "light":  # the live story once; the dark theme reads it back after the fact
                    start = datetime.datetime(2026, 11, 9, 0, 0, tzinfo=datetime.timezone.utc)
                    at = lambda minutes: (start + datetime.timedelta(minutes=minutes)).isoformat()  # noqa: E731
                    _emit_ws_frame(page, stored({"task_id": "card-parent", "chat_id": 1, "ts": at(0), "is_progress": True,
                                                 "content": "Parent gathers its helpers' reports", "narration": True},
                                                {"type": "chat", "role": "assistant"}))
                    for minute, tid in enumerate(("card-child", "card-child-stale"), start=1):
                        axes = _pending_axes(tid, "")
                        write_task_result(root, tid, "completed", chat_id=1, result=f"Report from {tid}",
                                          terminal_origin="model_final", reason_code="final_message", outcome_axes=axes,
                                          **{k: v for k, v in CHILD.items() if k != "subagent_role"})
                        lineage = {"subagent_task_id": tid, **CHILD}
                        _emit_ws_frame(page, stored({"task_id": tid, "chat_id": 1, "ts": at(minute), "is_progress": True,
                                                     "content": f"Checking {tid}", "narration": True, "status": "running",
                                                     "subagent_event": "running", **lineage},
                                                    {"type": "chat", "role": "assistant"}))
                        notice = {"task_id": tid, "chat_id": 1, "ts": at(minute + 2), "is_progress": True,
                                  "role": "system", "system_type": "subagent_terminal_notice",
                                  "content": f"Subagent {tid} completed (researcher).", "subagent_event": "completed",
                                  "status": "completed", "result": f"Report from {tid}", "outcome_axes": axes,
                                  "reason_code": "final_message", **lineage}
                        _emit_ws_frame(page, stored(notice, {"type": "chat"}))
                        log_frame(page, {"type": "task_done", "task_id": tid, "chat_id": 1, "status": "completed",
                                         "outcome_axes": axes, "reason_code": "final_message", "ts": at(minute + 2),
                                         **{k: CHILD[k] for k in ("parent_task_id", "root_task_id")}})
                    settle(page)
                    for tid in ("card-child", "card-child-stale"):
                        expect(phase(page, tid)).to_have_text("Done with warnings", timeout=30000)
                    parent_before = page.locator('.chat-live-card[data-task-id="card-parent"]').first.evaluate(
                        "el => [el.querySelector('[data-live-phase]')?.textContent, el.dataset.finished || '']")
                    page.screenshot(path=str(evidence / f"{engine}-light-before.png"), animations="disabled")
                    assert all(resolve_pending_result_review(root, tid, f"rec-{tid}")
                               for tid in ("card-child", "card-child-stale"))
                    events = {event["task_id"]: event for event in (
                        json.loads(line) for line in (root / "logs" / "events.jsonl").read_text(encoding="utf-8")
                        .splitlines() if '"review_late_result"' in line)}
                    assert events["card-child"]["parent_task_id"] == "card-parent"
                    assert events["card-child"]["current_outcome"]["outcome_phase"] == "done"
                    # A newer state of card-child-stale (a custody debt recorded after its late PASS) reaches its card
                    # first, through its own terminal path, one minute after its late event was made.
                    write_task_result(root, "card-child-stale", "completed", delegated_runs_unreconciled=["run-x"])
                    later = (datetime.datetime.fromisoformat(events["card-child-stale"]["ts"])
                             + datetime.timedelta(minutes=1)).isoformat()
                    stale_axes = _pending_axes("card-child-stale", "")
                    log_frame(page, {"type": "task_done", "task_id": "card-child-stale", "chat_id": 1,
                                     "status": "completed", "outcome_axes": stale_axes, "reason_code": "final_message",
                                     "delegated_runs_unreconciled": ["run-x"], "ts": later,
                                     **{k: CHILD[k] for k in ("parent_task_id", "root_task_id")}})
                    ghost = {**events["card-child"], "task_id": "card-child-ghost", "record_id": "rec-ghost"}
                    for event in (events["card-child"], events["card-child-stale"], events["card-child"], ghost):
                        log_frame(page, event)  # card-child twice: a replay changes nothing
                    parent_after = page.locator('.chat-live-card[data-task-id="card-parent"]').first.evaluate(
                        "el => [el.querySelector('[data-live-phase]')?.textContent, el.dataset.finished || '']")
                    assert parent_after == parent_before, "the parent card is not the child's"
                    visits = ("light-live", "light-reloaded")
                else:
                    visits = ("dark-reloaded",)
                for step in visits:
                    if step.endswith("reloaded"):
                        page.reload(wait_until="domcontentloaded")
                    look(page, step)
                assert not errors.unexpected(), errors
                context.close()
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_late_outcome_keeps_its_microsecond_order_on_root_and_child_cards(direct_server_with_data, tmp_path, monkeypatch,
                                                                           engine):
    """Astra, 10 Nov 2026 (C1): a stored revision carries microseconds, and a custody warning can land inside the
    millisecond of the late PASS before it. Read to the millisecond, the delayed older PASS repainted Done over it. On a
    finished root and a finished child, an outcome older by 688 µs changes nothing on the open card whose clock took the
    newer frame, and after a reload whose clock is the stored row's revision, on roots and children alike. The same
    revision again repaints the same outcome; a truly later outcome inside that millisecond paints Done, and the older
    warning cannot return. The stored rows and announcements are production; only the writer's clock is set, to make
    the millisecond exact."""
    import datetime
    import json
    import time

    from playwright.sync_api import expect, sync_playwright
    from ouroboros import dialogue_store, late_review_marks as late, review_ledger, task_results
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.terminal_projection import _project_row, terminal_projection_owed
    from supervisor.log_addressing import address_task_event
    from supervisor.message_bus import log_chat
    from tests.ui_chat_viewport_smoke import (
        _CAPTURE_TEST_SOCKET, _OBSERVE_STATE_READS, _emit_ws_frame, _wait_socket_open_quiescent,
    )

    root = direct_server_with_data["data_dir"]
    evidence = producer_evidence_dir(tmp_path / "screenshots", "result-review-microseconds",
                                     env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    evidence.mkdir(parents=True, exist_ok=True)
    root_id, child_id = "card-us-root", "card-us-child"
    tasks = (root_id, child_id)
    report = f"Report from {child_id}"
    warned = {root_id: "Some delegated work was never reconciled.", child_id: report}
    cleared = {root_id: "", child_id: report}
    monkeypatch.setattr(review_ledger, "load_record", lambda _root, record_id: {
        "record_id": record_id, "subject": {"diff_sha": "current"}, "verdict": {"aggregate": "PASS"},
        "ts": "2026-11-10T00:00:00+00:00"})
    now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()  # noqa: E731

    def stored(row, frame):  # a progress row as ``message_bus`` keeps it, and the frame its live socket carried
        dialogue_store.append(root, "progress", row)
        return {**row, **frame}

    def log_frame(page, event):  # what bridge.push_log broadcasts for one addressed event
        addressed = address_task_event(None, root, dict(event))
        _emit_ws_frame(page, {"type": "log", "data": addressed, "chat_id": int(addressed.get("chat_id") or 0)})

    def card(page, task_id):
        return page.locator(f'.chat-live-card[data-task-id="{task_id}"]').first

    def view(page, task_id):  # everything a frame the card rejects must leave as it was, and where the card stands
        return card(page, task_id).evaluate("""el => ({
            phase: el.querySelector('[data-live-phase]').textContent,
            activity: el.querySelector('[data-live-activity]').textContent,
            finished: el.dataset.finished || '',
            timeline: [...el.querySelector('[data-live-timeline]').children].map(row => row.textContent),
            place: [...el.parentNode.children].indexOf(el)})""")

    def picture(page, step):
        for task_id in tasks:
            if task_id == child_id:  # a helper is read under its root's map once picked there
                pick_on_map(page, task_id)
            card(page, task_id).evaluate("el => el.scrollIntoView({block: 'center'})")
            card(page, task_id).screenshot(path=str(evidence / f"{engine}-{step}-{task_id}.png"), animations="disabled")

    reads = {"open": 0, "at": 0.0}

    def note_history(request, step):  # a card that first finishes schedules its own history read
        if "/api/chat/history" in request.url:
            reads.update(open=reads["open"] + step, at=time.monotonic())

    def settle(page):  # the server's own ending rows and those reads land before the late frames, never between
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and (any(terminal_projection_owed(tid, load_task_result(root, tid) or {})
                                                   for tid in tasks) or reads["open"]
                                               or time.monotonic() - reads["at"] < 1.5):
            page.wait_for_timeout(250)
        assert not reads["open"], "a history read stayed open"

    def stamped(moment, write, *args, **kwargs):  # the production writer, at an exact moment of its own clock
        with monkeypatch.context() as patch:
            patch.setattr(task_results, "utc_now_iso", lambda: moment)
            return write(*args, **kwargs)

    frames, kept, painted, changes = {}, {}, {}, {}

    def facts(state):  # what a repaint of the same outcome must keep; the outcome row's time is the revision it took
        return {**state, "timeline": [re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", "", row) for row in state["timeline"]]}

    def keeps(page, task_id, frame, step, replay=False):  # recorded per case: the first red case must not hide the others
        before = view(page, task_id)
        log_frame(page, frame)
        after = view(page, task_id)
        kept[(task_id, step)] = (facts(after) == facts(before)) if replay else after == before
        if not kept[(task_id, step)]:
            changes[f"{task_id} / {step}"] = {"before": before, "after": after}

    def paints(page, task_id, frame, headline, line, step):
        log_frame(page, frame)
        expect(card(page, task_id).locator('[data-live-phase]').first).to_have_text(headline, timeout=30000)
        painted[(task_id, step)] = card(page, task_id).locator('[data-live-activity]').first.inner_text() == line

    def reloaded(page, headline):
        page.reload(wait_until="domcontentloaded")
        _wait_socket_open_quiescent(page)
        for task_id in tasks:
            expect(card(page, task_id).locator('[data-live-phase]').first).to_have_text(headline, timeout=30000)
        settle(page)

    def parent(page):
        return card(page, "card-parent").evaluate(
            "el => [el.querySelector('[data-live-phase]')?.textContent, el.dataset.finished || '']")

    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            context = browser.new_context(viewport={"width": 1100, "height": 750}, reduced_motion="reduce")
            page = context.new_page()
            errors = PageErrors(page, engine)
            page.add_init_script(f"({_CAPTURE_TEST_SOCKET})(); ({_OBSERVE_STATE_READS})();")
            page.on("request", lambda request: note_history(request, 1))
            page.on("requestfinished", lambda request: note_history(request, -1))
            page.on("requestfailed", lambda request: note_history(request, -1))
            page.goto(direct_server_with_data["url"], wait_until="domcontentloaded")
            _wait_socket_open_quiescent(page)
            answer = "The report whose order is checked."
            ended = write_task_result(root, root_id, "completed", chat_id=1, root_task_id=root_id, delegation_role="root",
                                      result=answer, terminal_origin="model_final", reason_code="final_message",
                                      outcome_axes=_pending_axes(root_id, ""))
            summary = _project_row(root_id, ended, {}, {"chat_id": 1})
            _emit_ws_frame(page, stored({"task_id": root_id, "chat_id": 1, "content": "Checking the order",
                                         "ts": summary["ts"], "narration": True},
                                        {"type": "chat", "role": "assistant", "is_progress": True}))
            log_chat("out", 1, 1, answer, task_id=root_id, drive_root=root)
            _emit_ws_frame(page, {"type": "chat", "role": "assistant", "chat_id": 1, "task_id": root_id, "content": answer})
            dialogue_store.append(root, "chat", summary)
            _emit_ws_frame(page, {**summary, "type": "chat", "role": "system", "system_type": "task_summary",
                                  "content": summary["text"]})
            write_task_result(root, "card-parent", "running", chat_id=1, root_task_id="card-parent", delegation_role="root")
            _emit_ws_frame(page, stored({"task_id": "card-parent", "chat_id": 1, "ts": now(), "is_progress": True,
                                         "content": "Parent gathers its helpers' reports", "narration": True},
                                        {"type": "chat", "role": "assistant"}))
            axes = _pending_axes(child_id, "")
            write_task_result(root, child_id, "completed", chat_id=1, result=report, terminal_origin="model_final",
                              reason_code="final_message", outcome_axes=axes,
                              **{k: v for k, v in CHILD.items() if k != "subagent_role"})
            lineage = {"subagent_task_id": child_id, **CHILD}
            _emit_ws_frame(page, stored({"task_id": child_id, "chat_id": 1, "ts": now(), "is_progress": True,
                                         "content": "Checking the order", "narration": True, "status": "running",
                                         "subagent_event": "running", **lineage},
                                        {"type": "chat", "role": "assistant"}))
            finished = now()
            _emit_ws_frame(page, stored({"task_id": child_id, "chat_id": 1, "ts": finished, "is_progress": True,
                                         "role": "system", "system_type": "subagent_terminal_notice",
                                         "content": f"Subagent {child_id} completed (researcher).",
                                         "subagent_event": "completed", "status": "completed", "result": report,
                                         "outcome_axes": axes, "reason_code": "final_message", **lineage},
                                        {"type": "chat"}))
            log_frame(page, {"type": "task_done", "task_id": child_id, "chat_id": 1, "status": "completed",
                             "outcome_axes": axes, "reason_code": "final_message", "ts": finished,
                             **{k: CHILD[k] for k in ("parent_task_id", "root_task_id")}})
            settle(page)
            for task_id in tasks:
                expect(card(page, task_id).locator('[data-live-phase]').first).to_have_text("Done with warnings", timeout=30000)
            parent_before = parent(page)

            # One millisecond, later than anything these cards have shown: the PASS, the custody warning 688 µs after
            # it (the reproduction's real interval), and a clean state 112 µs after that.
            base = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=2)).replace(microsecond=147169)
            older, newer, latest = (base + datetime.timedelta(microseconds=by) for by in (0, 688, 800))
            assert older.isoformat()[:23] == latest.isoformat()[:23]
            for task_id in tasks:
                assert stamped(older.isoformat(), late.resolve_pending_result_review, root, task_id, f"rec-{task_id}")
                stale = next(row for row in map(json.loads, (root / "logs" / "events.jsonl").read_text(encoding="utf-8")
                                                .splitlines()) if row.get("task_id") == task_id)
                row = stamped(newer.isoformat(), write_task_result, root, task_id, "completed",
                              delegated_runs_unreconciled=["run-x"])
                warning = {**stale, "current_outcome": late.late_current_outcome(root, row)}
                assert [frame["current_outcome"]["outcome_phase"] for frame in (stale, warning)] == ["done", "warn"]
                assert [frame["current_outcome"]["revision"] for frame in (stale, warning)] == [older.isoformat(),
                                                                                                newer.isoformat()]
                frames[task_id] = {"stale": stale, "warning": warning}

                # The open card first takes the newer outcome, then the delayed older one arrives.
                paints(page, task_id, warning, "Done with warnings", warned[task_id], "live: the newer warning")
                keeps(page, task_id, warning, "live: the same revision again", replay=True)
                keeps(page, task_id, stale, "live: older by 688 microseconds")
                keeps(page, task_id, {**stale, "current_outcome": {**stale["current_outcome"], "revision": (
                    older - datetime.timedelta(milliseconds=2)).isoformat()}}, "live: older by 2 milliseconds")
            assert parent(page) == parent_before, "the parent card is not the child's"
            picture(page, "live-after-stale")

            # A reload's clock is the stored row's revision; the delayed older outcome must lose to it too.
            reloaded(page, "Done with warnings")
            for task_id in tasks:
                keeps(page, task_id, frames[task_id]["stale"], "reloaded: older by 688 microseconds")
                keeps(page, task_id, frames[task_id]["warning"], "reloaded: the same revision again", replay=True)
            picture(page, "reloaded-after-stale")

            # A later state of the row inside that millisecond is current, and an older warning cannot return over it.
            for task_id in tasks:
                row = stamped(latest.isoformat(), write_task_result, root, task_id, "completed",
                              delegated_runs_unreconciled=[])
                clean = {**frames[task_id]["stale"], "current_outcome": late.late_current_outcome(root, row)}
                assert clean["current_outcome"]["outcome_phase"] == "done" and clean["current_outcome"]["revision"] == latest.isoformat()
                paints(page, task_id, clean, "Done", cleared[task_id], "later: inside the same millisecond")
                keeps(page, task_id, frames[task_id]["warning"], "later: the older warning arrives after it")
            picture(page, "later-pass")
            reloaded(page, "Done")
            picture(page, "later-pass-reloaded")
            assert not errors.unexpected(), errors
            context.close()
        finally:
            browser.close()
    (evidence / f"{engine}-cases.json").write_text(json.dumps(
        {"kept": {" / ".join(key): value for key, value in kept.items()},
         "painted": {" / ".join(key): value for key, value in painted.items()}, "changes": changes}, indent=1),
        encoding="utf-8")
    assert all(kept.values()) and all(painted.values()), json.dumps(
        {"kept": {" / ".join(key): value for key, value in kept.items() if not value},
         "painted": {" / ".join(key): value for key, value in painted.items() if not value}, "changes": changes})


# Owner-facing promises of the two More paragraphs, independent of their renderer.
SETTINGS = {
    "OUROBOROS_TASK_REVIEW_MODE": (
        "Required also reviews an answer its task requires checked",
        "Ouroboros decides whether a revised result needs another",
        "A review already running can still answer after Off",
    ),
    "OUROBOROS_REVIEW_MAX_CYCLES": (
        "Counts paid review waves",
        "a failed one included",
        "result review per task",
        "code review per task with its subtasks, across every copy and repository it reviews",
        "a change review and a commit review spend the same count",
        "Continue carries it on",
        "skill review per task or snapshot",
        "Collecting and replaying a review is free",
    ),
}


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_settings_say_the_result_review_rules_in_both_themes(direct_server_with_data, tmp_path, engine):
    from playwright.sync_api import expect, sync_playwright

    fixture = direct_server_with_data
    evidence = producer_evidence_dir(tmp_path / "screenshots", "result-review-cards", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    evidence.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            for theme in ("light", "dark"):
                context = browser.new_context(viewport={"width": 1100, "height": 750}, color_scheme=theme,
                                              reduced_motion="reduce")
                page = context.new_page()
                errors = PageErrors(page, engine)
                page.goto(fixture["url"], wait_until="domcontentloaded")
                page.locator('[data-nav-page="settings"]').click()
                page.wait_for_selector(".settings-shell", timeout=30_000)
                for row_id, says in SETTINGS.items():
                    open_settings(page, "permissions", row=row_id)
                    section = setting_row(page, row_id)
                    more = section.locator('.settings-row-more')
                    more.locator('summary').click()
                    paragraph = more.locator('p')
                    expect(paragraph).to_be_visible()
                    for words in says:
                        expect(paragraph).to_contain_text(words)
                    section.evaluate("el => el.scrollIntoView({block: 'center'})")
                    assert page.evaluate("() => { const s = document.querySelector('[data-settings-page=permissions]');"
                                         " return s.scrollWidth - s.clientWidth; }") <= 1
                    slug = row_id.lower()
                    section.screenshot(path=str(evidence / f"settings-{engine}-{theme}-{slug}.png"), animations="disabled")
                page.screenshot(path=str(evidence / f"settings-{engine}-{theme}.png"), animations="disabled")
                assert not errors.unexpected(), errors
                context.close()
        finally:
            browser.close()



def _finish_axes(kind):
    """An ordinary card's axes as the production binder writes them for an author's finish (``_bind_review_run`` /
    ``_acceptance`` / ``_finish_pending``, then ``_review_axis``): over this answer's FAIL, after an earlier version's
    FAIL with a revised answer, or before any verdict."""
    from ouroboros.outcomes import _objective_axis, _review_axis
    from ouroboros.tools.review_result import _acceptance, _bind_review_run, _finish_pending

    trace = {}
    ctx = SimpleNamespace(_completion_selected={"rationale": PENDING_REASON if kind == "pending" else LONG_REASON},
                          task_metadata={}, task_id=f"finish-{kind}")
    if kind == "pending":
        _finish_pending(ctx, trace, "rec-pending", SimpleNamespace(diff_sha="current"))
    else:
        record = _record(kind, "FAIL", "earlier" if kind == "revised" else "current")
        run = _bind_review_run(trace, record, "current", "advisory", earlier_revision=kind == "revised")
        run["informed_finish"] = _acceptance(ctx, "current", record)
    review = _review_axis(trace)
    return {"execution": {"status": "ok"}, "review": review, "objective": _objective_axis(review)}


# name: (axes kind, what the author's finish went over, words the expanded card says beside its sending, words it never says)
FINISHES = {
    "fail": ("fail", {"kind": "same_answer", "verdict": "FAIL"}, [OVER_FAIL, LONG_REASON], [WITHOUT, REVISED, BEFORE]),
    "revised": ("revised", {"kind": "earlier_version", "verdict": "FAIL"}, [REVISED, LONG_REASON],
                [OVER_FAIL, WITHOUT, BEFORE]),
    "pending": ("pending", {"kind": "before_verdict", "verdict": ""}, [BEFORE, PENDING_REASON],
                [OVER_FAIL, WITHOUT, REVISED, "FAIL"]),
    "pass": ("pass", None, [], [OVER_FAIL, WITHOUT, REVISED, BEFORE, SENT, UNCONFIRMED]),
}
# The page's own history and task-detail reads, counted where the page makes them: asked, and answered (headers in).
_COUNT_CARD_READS = """() => {
    window.__cardReads = {history: {asked: 0, answered: 0}, task: {asked: 0, answered: 0}};
    const nativeFetch = window.fetch.bind(window);
    window.fetch = (input, init) => {
        const raw = typeof input === 'string' ? input : input?.url || String(input);
        const path = new URL(raw, location.href).pathname;
        const kind = path === '/api/chat/history' ? 'history' : path.startsWith('/api/tasks/') ? 'task' : '';
        if (!kind) return nativeFetch(input, init);
        window.__cardReads[kind].asked += 1;
        const reply = window.__cardReadGate ? window.__cardReadGate.then(() => nativeFetch(input, init)) : nativeFetch(input, init);
        const answered = () => { window.__cardReads[kind].answered += 1; };
        return reply.then((response) => { answered(); return response; }, (error) => { answered(); throw error; });
    };
}"""
# The open cards themselves, kept by node: a repaint must change these, never mount others in their place.
_KEEP_CARDS = """tids => {
    window.__openCards = Object.fromEntries(tids.map(tid => [tid,
        document.querySelector(`.chat-live-card[data-task-id="${tid}"]`)]));
    return tids.filter(tid => !window.__openCards[tid]);
}"""
_READ_KEPT = """tids => Object.fromEntries(tids.map(tid => {
    const kept = window.__openCards[tid];
    return [tid, {same: Boolean(kept) && kept === document.querySelector(`.chat-live-card[data-task-id="${tid}"]`),
                  connected: Boolean(kept?.isConnected), finished: kept?.dataset.finished || '',
                  phase: kept?.querySelector('[data-live-phase]')?.textContent || '',
                  line: kept?.querySelector('[data-live-activity]')?.textContent || ''}];
}))"""
# How many history and task reads had been answered when each kept card's line first said the words.
_WATCH_KEPT = """([tids, words]) => {
    const since = JSON.parse(JSON.stringify(window.__cardReads));
    window.__saidAt = {};
    for (const tid of tids) {
        const kept = window.__openCards[tid];
        new MutationObserver(() => {
            if (tid in window.__saidAt || !kept.querySelector('[data-live-activity]')?.textContent.includes(words)) return;
            const now = window.__cardReads;
            window.__saidAt[tid] = {history: now.history.answered - since.history.answered,
                                    task: now.task.answered - since.task.answered};
        }).observe(kept, {subtree: true, childList: true, characterData: true});
    }
}"""
_LINES_SAY = """([tids, words]) => tids.every(tid => document.querySelector(
    `.chat-live-card[data-task-id="${tid}"] [data-live-activity]`)?.textContent.includes(words))"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("typed", [False, True], ids=["legacy", "typed"])
def test_one_screen_separates_the_authors_decision_from_whether_that_exact_answer_reached_its_room(
        direct_server_with_data, tmp_path, monkeypatch, engine, typed):
    """Four ordinary root cards of one room: the author's three finishes (over this answer's FAIL, a revised answer
    after an earlier FAIL, before any verdict) and a clean PASS, each a synthetic stored final. Each ending is the real
    ``_handle_task_done``: it publishes the card row to the served store, and its ``task_done`` frame is captured from
    the real bridge's ``push_log``, encoded by the server's ``_encode`` and relayed to the page's socket (the server is
    its own process; this wire is the one stand-in). The notification rings from that same frame. Then the native sender
    writes and acknowledges each answer late via ``_handle_send_message`` in the disposable room: a typed receipt
    of this attempt marks the card and ``_refresh_card`` pushes ``task_outcome_updated``; an older sender's untyped
    receipt and a PASS push nothing. The same open cards are read after the history sync that follows each
    ``task_done``, again once the acknowledgement is durable but before its frame, and after the relay, while any
    history or task reads caused by the sender's new chat row are held back without changing their responses. A
    reload reads the served history. Separately, an admitted Continue fixture checks the earlier episode's own
    cause in that history. Progress rows are synthetic scaffolding. Nothing patches a receipt into being or contacts
    an external transport."""
    import json
    import time
    from collections import deque
    from datetime import datetime, timedelta, timezone
    from urllib.parse import parse_qs, urlparse

    from playwright.sync_api import expect, sync_playwright

    from ouroboros import dialogue_store
    from ouroboros.gateway.ws import _encode
    from ouroboros.headless import prepare_terminal_task_files
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_store import patch_document
    from supervisor import events_chat_delivery as delivery
    from supervisor import message_bus
    from supervisor import terminal_delivery as td
    from supervisor.events import _handle_task_done
    from tests.test_task_done_durable_vs_transport import _mk_ctx
    from tests.test_terminal_card_delivery_states import ATTEMPT, _send, _stated, _stored
    from tests.ui_chat_viewport_smoke import (
        _CAPTURE_TEST_SOCKET,
        _OBSERVE_STATE_READS,
        _emit_ws_frame,
        _wait_socket_open_quiescent,
        _wait_state_reads_quiescent,
    )

    fixture = direct_server_with_data
    root = fixture["data_dir"]
    evidence = producer_evidence_dir(tmp_path / "screenshots", "result-review-finish-delivery",
                                     env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    evidence.mkdir(parents=True, exist_ok=True)
    mode = "typed" if typed else "legacy"
    tids = {name: f"card-{name}" for name in FINISHES}
    author = [name for name, fields in FINISHES.items() if fields[0] != "pass"]
    repainted = author if typed else []  # only a typed receipt of this attempt confirms the sending
    record = {"task_done": {}, "banners": {}, "receipts": {}, "acked": [], "window": {}, "said_at": {}, "reloaded": {}}

    def reading(name, sent):
        """(headline, words the expanded card says, words it never says) beside a confirmed or unconfirmed sending."""
        kind, _over, says, never = FINISHES[name]
        if kind == "pass":
            return "Done", says, never
        word, other = (SENT, UNCONFIRMED) if sent else (UNCONFIRMED, SENT)
        return "Done with warnings", [*says, word], [*never, other]

    # The one stand-in: the server's WebSocket. The real bridge's frames, encoded as the server encodes them.
    wire = []

    def broadcast(frame):
        wire.append(json.loads(_encode(frame)))
        return True

    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = broadcast
    monkeypatch.setattr(delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    monkeypatch.setattr(message_bus, "DATA_DIR", root)  # the served install's store, never the test process's
    monkeypatch.setattr(message_bus, "try_get_bridge", lambda: bridge)

    # What the page asks of the server for these cards, and what the server itself sends about them.
    net = {"open": 0, "at": time.monotonic(), "history": 0, "endings": []}

    def card_read(url):
        path = urlparse(url).path
        return "history" if path == "/api/chat/history" else "task" if path.startswith("/api/tasks/") else ""

    def asked(request):
        if which := card_read(request.url):
            net["open"] += 1
            net["history"] += 1 if which == "history" else 0
            net["at"] = time.monotonic()

    def answered(request):
        if card_read(request.url):
            net["open"] -= 1
            net["at"] = time.monotonic()

    def heard(payload):
        try:
            frame = json.loads(payload)
        except (TypeError, ValueError):
            return
        data = frame.get("data") if frame.get("type") == "log" else frame
        if isinstance(data, dict) and data.get("task_id") in tids.values() and (
                data.get("type") in ("task_done", "task_outcome_updated", "review_late_result")
                or data.get("system_type") == "task_summary"):
            net["endings"].append(frame)

    def settle(page, quiet=1.5, limit=60):
        deadline = time.monotonic() + limit
        while net["open"] or time.monotonic() - net["at"] < quiet:
            assert time.monotonic() < deadline, ("history and task reads never settled", net)
            page.wait_for_timeout(100)

    def look(page, name, step, headline, says, never):
        card = page.locator(f'.chat-live-card[data-task-id="{tids[name]}"]')
        expect(card.locator('[data-live-phase]')).to_have_text(headline, timeout=30_000)
        if card.get_attribute("data-expanded") != "1":
            card.locator('[data-live-disclosure]').click()
        for words in says:
            expect(card).to_contain_text(words)
        text = card.inner_text()
        assert not [words for words in never if words in text], (name, step, text)
        assert "delivered this answer" not in text and f"The answer of {name}." not in text, (name, step)
        card.evaluate("el => el.scrollIntoView({block: 'center'})")
        card.screenshot(path=str(evidence / f"{engine}-{mode}-{step}-{name}.png"), animations="disabled")

    events = {}

    def end(page, name):
        """One ordinary ending: the stored final, the real task_done and every frame it pushed, relayed unchanged."""
        kind, over, says, _never = FINISHES[name]
        tid = tids[name]
        axes = _axes("clean-pass") if kind == "pass" else _finish_axes(kind)
        assert axes["review"].get("author_finish_over") == over, (name, axes["review"])
        ended = datetime.now(timezone.utc)
        progress = {"task_id": tid, "chat_id": 1, "content": f"Checking {name}",
                    "ts": (ended - timedelta(seconds=1)).isoformat(), "narration": True}
        dialogue_store.append(root, "progress", progress)  # scaffolding: the card's earlier activity, no producer
        event = _stored(root, tid, f"The answer of {name}.", axes, chat_id=1, root_task_id=tid,
                        delegation_role="root", reason_code="final_message")
        # The real builder carries the stored attempt into the event the sender acknowledges later.
        assert (event.get("task_attempt"), event.get("terminal_origin")) == (ATTEMPT, "model_final"), event
        if not typed:  # an older sender's event: model_final alone cannot confirm the physical attempt
            del event["task_attempt"]
        events[name] = event
        sent = []
        ctx = _mk_ctx(root, sent, [])
        ctx.bridge = bridge
        task = {"id": tid, "type": "task", "chat_id": 1, "_attempt": ATTEMPT}
        ctx.RUNNING[tid] = {"task": task, "attempt": ATTEMPT}
        assert not prepare_terminal_task_files(root, task)["error"]
        start = len(wire)
        _handle_task_done({"type": "task_done", "task_id": tid, "task_type": "task", "worker_id": 0, "chat_id": 1,
                           "status": "completed", "ts": ended.isoformat(), "_files_prepared_attempt": ATTEMPT}, ctx)
        pushed = wire[start:]
        assert sent == [], sent  # a root's ending reaches the room as its pushed frame and stored row, no chat send
        (done,) = [frame for frame in pushed if frame.get("type") == "log" and frame["data"].get("type") == "task_done"
                   and frame["data"].get("task_id") == tid]
        data = record["task_done"][name] = done["data"]
        assert (done["chat_id"], data["chat_id"], data["status"]) == (1, 1, "completed"), data
        (card,) = [entry.row for entry in dialogue_store.iter_probes(root, "chat", [("task_id", tid)])
                   if entry.row.get("summary_id") == f"task-terminal:{tid}"]
        stated = [] if kind == "pass" else ["answer_delivery_unconfirmed"]
        assert _stated(data["outcome_axes"]) == stated == _stated(card["outcome_axes"]), (name, data)
        if kind != "pass":
            assert data["outcome_axes"]["review"]["author_finish_over"] == over, data
            assert data["task_attempt"] == ATTEMPT and data["revision"], data
        # Back to back, as the server streams them: no census lands between the card's activity and its ending.
        _emit_ws_frame(page, {**progress, "type": "chat", "role": "assistant", "is_progress": True})
        for frame in pushed:
            _emit_ws_frame(page, frame)
        tag = f"conclusion:{tid}"  # only a live task_done rings; a history row never does (notifications.js)
        page.wait_for_function("tag => Object.hasOwn(window.testBanners, tag)", arg=tag)
        body = record["banners"][name] = page.evaluate("tag => window.testBanners[tag]", tag)
        if kind == "pass":
            assert body == "Done", body
        else:  # the frame's own facts, 140 characters: the decision first, never a sending it did not record
            assert body.startswith(f"Done with warnings: {says[0][:100]}") and "Ouroboros sent" not in body, body
        _wait_state_reads_quiescent(page)
        settle(page)  # the history sync each task_done starts lands before the next ending

    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            context = browser.new_context(viewport={"width": 1100, "height": 750}, color_scheme="light",
                                          reduced_motion="reduce")
            page = context.new_page()
            errors = PageErrors(page, engine)
            page.on("request", asked)
            page.on("requestfinished", answered)
            page.on("requestfailed", answered)
            page.on("websocket", lambda socket: socket.on("framereceived", heard))
            page.add_init_script(f"({_CAPTURE_TEST_SOCKET})(); ({_OBSERVE_STATE_READS})(); ({_COUNT_CARD_READS})();")
            # The OS is not part of this test. Run the real notification subscription with text enabled.
            page.add_init_script("""window.testBanners = {}; window.Notification = class {
                static permission = 'granted'; constructor(_title, {tag, body}) {window.testBanners[tag] = body;}
            }; localStorage.setItem('ouroboros.notifications',JSON.stringify({enabled:true,show_text:true,sound:false}));""")
            page.goto(fixture["url"], wait_until="domcontentloaded")
            _wait_socket_open_quiescent(page)
            settle(page)
            for name in FINISHES:
                end(page, name)
            for name in FINISHES:  # live, after each ending's history sync: the sending is not confirmed yet
                look(page, name, "live-unconfirmed", *reading(name, False))
            settle(page)
            assert page.evaluate(_KEEP_CARDS, list(tids.values())) == []
            page.screenshot(path=str(evidence / f"{engine}-{mode}-live-unconfirmed.png"), animations="disabled")

            # The late acknowledgement of each answer, by the native sender, while those cards stay open.
            # Writing the answer row may start a history refresh. Hold its response (and task details) so the
            # receipt frame is the only way the already-open card can learn of delivery. Reload is unmodified.
            page.evaluate("() => {window.__cardReadGate = new Promise(resolve => {window.__releaseCardReads = resolve;});}")
            start = len(wire)
            for name in FINISHES:
                assert _send(root, events[name], register=False) == [1], name  # the actual sender wrote and read the answer in Main
                (receipt,) = td.terminal_answer_receipts(root, tids[name])["delivered"]
                record["receipts"][name] = receipt
                if typed:
                    assert (receipt.get("task_attempt"), receipt.get("terminal_origin")) == (ATTEMPT, "model_final"), (
                        "Sender did not retain the final event's attempt and origin; typed delivery is unproved", name)
                else:
                    assert receipt.get("task_attempt") is None, receipt
            acked = record["acked"] = wire[start:]
            for name, tid in tids.items():
                mine = [frame for frame in acked if frame.get("type") == "log"
                        and frame["data"].get("type") == "task_outcome_updated" and frame["data"].get("task_id") == tid]
                stored = load_task_result(root, tid)
                marker = stored["canonical_terminal_projection"]
                if name not in repainted:  # an untyped receipt and a PASS: nothing to repaint
                    assert mine == [], (name, mine)
                    if name in author:
                        assert not marker.get("answer_sent_to"), (name, marker)
                    continue
                assert marker["answer_sent_to"] == {"chat_id": 1, "delivery_id": events[name]["delivery_id"]}, marker
                (frame,) = mine
                data, done = frame["data"], record["task_done"][name]
                current = data["current_outcome"]
                assert (frame["chat_id"], data["chat_id"], data["task_attempt"]) == (1, 1, ATTEMPT), data
                assert "outcome_axes" not in data, data  # the card repaints from the nested current outcome alone
                assert (current["task_id"], current["task_attempt"]) == (tid, ATTEMPT), current
                assert done["revision"] < current["revision"] <= stored["updated_at"], (done["revision"], current)
                assert _stated(current["outcome_axes"]) == ["answer_sent"], current
                assert current["outcome_axes"]["review"]["author_finish_over"] == FINISHES[name][1], current
            # Durable on the served install, not yet relayed: neither a history read nor the server may repaint them.
            page.wait_for_timeout(2000)
            before = page.evaluate(_READ_KEPT, list(tids.values()))
            for name, tid in tids.items():
                kept = before[tid]
                assert kept["same"] and kept["connected"] and kept["finished"] == "1", (name, kept)
                assert SENT not in kept["line"] and (UNCONFIRMED in kept["line"]) == (name in author), (name, kept)
            assert not net["endings"], net
            page.evaluate(_WATCH_KEPT, [[tids[name] for name in repainted], SENT])
            for frame in acked:
                _emit_ws_frame(page, frame)
            if repainted:
                page.wait_for_function(_LINES_SAY, arg=[[tids[name] for name in repainted], SENT], timeout=30_000)
            page.wait_for_timeout(1000)
            after = page.evaluate(_READ_KEPT, list(tids.values()))
            said = record["said_at"] = page.evaluate("() => window.__saidAt")
            for name, tid in tids.items():
                kept = after[tid]
                assert kept["same"] and kept["connected"] and kept["finished"] == "1", (name, kept)
                if name in repainted:
                    assert said.get(tid) == {"history": 0, "task": 0}, (name, said)
                    assert SENT in kept["line"] and UNCONFIRMED not in kept["line"], (name, kept)
                else:
                    assert SENT not in kept["line"] and (UNCONFIRMED in kept["line"]) == (name in author), (name, kept)
            assert not net["endings"], net
            record["window"] = {"before": before, "after": after}
            page.evaluate("() => {delete window.__cardReadGate; window.__releaseCardReads();}")
            for name in FINISHES:
                headline, says, never = reading(name, name in repainted)
                if name in repainted:  # the line states the sending; an ending row keeps the words it was written with
                    never = [words for words in never if words != UNCONFIRMED]
                look(page, name, "live-acknowledged", headline, says, never)
            page.screenshot(path=str(evidence / f"{engine}-{mode}-live-acknowledged.png"), animations="disabled")
            assert not errors.unexpected(), errors
            page.close()

            def main_history(response):
                url = urlparse(response.url)
                return url.path == "/api/chat/history" and not {"chat_id", "cursor", "around"} & set(parse_qs(url.query))

            def stated_by(row):
                axes = row.get("outcome_axes")
                return tuple(_stated(axes)) if isinstance(axes, dict) and isinstance(axes.get("objective"), dict) else None

            # A reload, no test hooks: the served history states what the store holds for the same tasks.
            page = context.new_page()
            errors = PageErrors(page, engine)
            with page.expect_response(main_history, timeout=30_000) as served:
                page.goto(fixture["url"], wait_until="domcontentloaded")
            assert served.value.ok, served.value.status
            rows = served.value.json()["messages"]
            for name, tid in tids.items():
                # Main annotates the current ending's carrier; a root receipt copying its publication's ending reads that
                # same current ending (``restate_copied_endings``), so every row of the task states one sending.
                said = {stated_by(row) for row in rows if row.get("task_id") == tid} - {None}
                record["reloaded"][name] = sorted(map(str, said))
                expected = (() if name not in author else ("answer_sent",) if name in repainted
                            else ("answer_delivery_unconfirmed",))
                assert said == {expected}, (name, said, [(r.get('role'), r.get('system_type'), r.get('is_progress'),
                    r.get('task_attempt'), r.get('outcome_final'), tuple(r)) for r in rows if r.get('task_id') == tid])
            for name in FINISHES:
                look(page, name, "reloaded", *reading(name, name in repainted))
            page.screenshot(path=str(evidence / f"{engine}-{mode}-reloaded.png"), animations="disabled")

            # Seed only admission for this separate reader. No Continue operation, new on-wire ending, or edited receipt.
            prior, later = tids["fail"], "later-episode"
            binding = {"predecessor_task_id": prior, "successor_task_id": later, "chat_id": 1}
            claim = {"state": "admitted", "successor_task_id": later, "binding": binding,
                     "binding_sha256": binding_sha(binding)}
            write_task_result(root, later, "running", chat_id=1, root_task_id=later, delegation_role="root", task_attempt=1)
            dialogue_store.append(root, "progress", {"task_id": later, "chat_id": 1, "task_attempt": 1,
                "content": "Checking the next report", "ts": datetime.now(timezone.utc).isoformat(), "narration": True})
            patch_document(root, prior, lambda result: {**result, "continued_by": claim})
            with page.expect_response(main_history, timeout=30_000) as served:
                page.reload(wait_until="domcontentloaded")
            assert served.value.ok, served.value.status
            (prior_row,) = [row for row in served.value.json()["messages"] if row.get("task_id") == prior
                            and row.get("is_progress") and row.get("outcome_final") is True]
            assert stated_by(prior_row) == (("answer_sent",) if typed else ("answer_delivery_unconfirmed",)), prior_row
            offer = record["continued"] = prior_row["continuation_offer"]
            assert (offer["state"], offer["successor_task_id"]) == ("admitted", later), offer
            successor = page.locator(f'.chat-live-card[data-task-id="{later}"]')
            if successor.get_attribute("data-expanded") != "1":
                successor.locator('[data-live-disclosure]').click()
            episode = successor.locator('[data-episode="1"] .chat-live-episode-cause')
            expect(episode).to_contain_text(OVER_FAIL)
            expect(episode).to_contain_text(SENT if typed else UNCONFIRMED)
            expect(episode).not_to_contain_text(UNCONFIRMED if typed else SENT)
            successor.evaluate("el => el.scrollIntoView({block: 'center'})")
            successor.screenshot(path=str(evidence / f"{engine}-{mode}-continued-episode.png"), animations="disabled")
            assert not errors.unexpected(), errors
            context.close()
        finally:
            (evidence / f"{engine}-{mode}-wire.json").write_text(
                json.dumps(record, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
            browser.close()
