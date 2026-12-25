"""My human's press of Start opens one first meeting (``supervisor.first_meeting``): admitted once, in Main whatever
owner chat is bound, as the host's prompt for the press; never twice across starts, never without a record, and
not at all when nothing is owed or a message of mine to my human already exists."""

from __future__ import annotations

import json

import pytest

from supervisor import first_meeting as meeting

PRESSED = "2026-11-21T10:47:12.000000+00:00"


@pytest.fixture
def boot(monkeypatch, tmp_path):
    """One supervisor start over an in-memory state, a recorded queue and a stubbed dialogue read."""
    from ouroboros import dialogue_store
    from supervisor import queue, state

    store = {"owner_chat_id": None, "owner_id": None, meeting.FIRST_MEETING_KEY: meeting.owed(PRESSED)}
    admitted, answers, exchange = [], [], {"value": (False, False)}
    modes = {"chosen": "advanced", "process": "advanced"}  # the access level Finish saved, and the one this process runs
    monkeypatch.setattr(state, "load_state", lambda: json.loads(json.dumps(store)))
    monkeypatch.setattr("ouroboros.config.load_settings", lambda *a, **k: {"OUROBOROS_RUNTIME_MODE": modes["chosen"]})
    monkeypatch.setattr("ouroboros.config.get_runtime_mode", lambda: modes["process"])

    def update_state(mutator, **_kwargs):
        mutator(store)
        return dict(store)

    def enqueue(task, **kwargs):
        admitted.append(task)
        assert kwargs == {"durable": True}  # its row is saved before its receipt and before its answer (#2799)
        return answers.pop(0) if answers else dict(task)

    def owner_exchange(_root):
        if isinstance(exchange["value"], Exception):
            raise exchange["value"]
        return exchange["value"]

    monkeypatch.setattr(state, "update_state", update_state)
    real_enqueue = queue.enqueue_with_admission_receipt  # the host's own, for a test that drives it
    monkeypatch.setattr(queue, "enqueue_with_admission_receipt", enqueue)
    monkeypatch.setattr(queue, "PENDING", [])  # what an earlier start left queued or running, read on a duplicate
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(dialogue_store, "owner_exchange", owner_exchange)
    (tmp_path / "logs").mkdir()

    def rows():
        path = tmp_path / "logs" / "events.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    yield type("Boot", (), {"store": store, "admitted": admitted, "answers": answers, "exchange": exchange, "modes": modes,
                            "root": tmp_path, "rows": staticmethod(rows), "real_enqueue": staticmethod(real_enqueue),
                            "start": staticmethod(lambda: meeting.admit_first_meeting(tmp_path))})


def test_a_fresh_setup_opens_one_meeting_in_main_and_a_second_start_none(boot):
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID

    assert boot.start() == "admitted"
    [root] = boot.admitted
    assert (root["chat_id"], root["delegation_role"], root["root_task_id"]) == (WEB_UI_CHAT_ID, "root", root["id"])
    assert root["metadata"]["objective_author"] == {"kind": "ui_control", "control": "setup_start"}
    assert root["metadata"]["ui_control"] == {"name": "setup_start", "pressed_at": PRESSED}
    assert root["text"] == meeting.objective(PRESSED) and PRESSED in root["text"]
    assert root["_require_unique_task_id"] is True and root["_require_worker_pool"] is True
    record = boot.store[meeting.FIRST_MEETING_KEY]
    assert (record["state"], record["task_id"], record["chat_id"]) == ("admitted", root["id"], WEB_UI_CHAT_ID)
    assert boot.start() == "none" and len(boot.admitted) == 1  # the next start, and every later one: nothing
    assert [row["outcome"] for row in boot.rows()] == ["admitted"]


def test_the_meeting_reads_the_page_of_its_press_as_a_turn_reads_a_messages(boot):
    from ouroboros.client_surface import owner_client_fact

    surface = {"ua": "Test/1", "timezone": "Europe/Moscow", "language": "ru-RU"}
    boot.store[meeting.FIRST_MEETING_KEY] = meeting.owed(PRESSED, surface)
    assert boot.start() == "admitted"
    assert owner_client_fact(boot.admitted[0]["metadata"]) == surface
    assert boot.admitted[0]["text"] == meeting.objective(PRESSED), "a fact beside the press, no word on how to greet"


def test_the_press_s_root_goes_to_main_whatever_owner_chat_is_bound_or_unread(boot):
    """Owner item 1: the press was made in setup, so its work is in Main, never an external chat bound in between,
    and a binding that cannot be read does not hold back work whose room the owner already chose."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID

    boot.store["owner_chat_id"] = 4242  # my human's first message arrived before this start (a Telegram chat)
    assert boot.start() == "admitted" and boot.admitted[-1]["chat_id"] == WEB_UI_CHAT_ID != 4242
    boot.store.update({meeting.FIRST_MEETING_KEY: meeting.owed(PRESSED), "_recovery": {"unconfirmed": ["owner_chat_id"]}})
    assert boot.start() == "admitted" and boot.admitted[-1]["chat_id"] == WEB_UI_CHAT_ID and len(boot.admitted) == 2
    assert boot.store[meeting.FIRST_MEETING_KEY]["chat_id"] == WEB_UI_CHAT_ID


def test_a_restart_into_the_chosen_access_level_comes_first_and_the_meeting_waits_for_it(boot):
    """Setup chose an access level this process does not run (it applies from the next start: ``restart_required``):
    nothing is admitted here, the meeting stays owed, and the restarted process running that level admits it, so it
    never runs under a level my human did not choose and a desktop restart never consumes it."""
    boot.modes.update(chosen="light", process="advanced")
    assert boot.start() == "deferred" and boot.admitted == []
    assert boot.store[meeting.FIRST_MEETING_KEY] == meeting.owed(PRESSED)
    assert boot.rows()[-1]["reason"] == "a restart into the chosen access level (light) comes first"
    boot.modes["process"] = "light"  # the restarted process
    assert boot.start() == "admitted" and len(boot.admitted) == 1


def test_nothing_is_owed_without_a_press_and_an_existing_message_of_mine_settles_it(boot):
    from ouroboros.store import StoreBusy

    boot.store.pop(meeting.FIRST_MEETING_KEY)  # a state minted without a recorded setup (Colab, headless, older)
    assert boot.start() == "none" and boot.admitted == [] and boot.rows() == []
    boot.store[meeting.FIRST_MEETING_KEY] = meeting.owed(PRESSED)
    boot.exchange["value"] = StoreBusy("dialogue store busy")
    assert boot.start() == "deferred" and boot.store[meeting.FIRST_MEETING_KEY]["state"] == "owed"
    boot.exchange["value"] = (True, True)  # we have already talked
    assert boot.start() == "not_needed" and boot.admitted == []
    assert boot.store[meeting.FIRST_MEETING_KEY]["state"] == "not_needed"
    assert boot.start() == "none"


def test_a_state_that_cannot_be_read_defers_the_meeting_and_never_fails_the_start(boot, monkeypatch):
    """«A start never fails on this» covers the state read too: unreadable, the meeting waits for the next start with a
    row saying why; readable again, it is admitted (rv2 C8)."""
    from supervisor import state

    readable = state.load_state
    monkeypatch.setattr(state, "load_state", lambda: (_ for _ in ()).throw(state.StateUnavailable("no_readable_copy")))
    assert boot.start() == "deferred" and boot.admitted == []
    assert boot.rows()[-1]["outcome"] == "deferred" and "StateUnavailable" in boot.rows()[-1]["reason"]
    monkeypatch.setattr(state, "load_state", readable)
    assert boot.start() == "admitted" and len(boot.admitted) == 1


def test_the_claim_precedes_the_admission_so_a_crash_retries_the_same_id_and_never_admits_twice(boot):
    boot.answers.append({"_admission_blocked": "worker_pool_unavailable", "_worker_pool_disabled_reason": "budget"})
    assert boot.start() == "refused"
    first = boot.admitted[-1]["id"]
    record = boot.store[meeting.FIRST_MEETING_KEY]
    assert (record["state"], record["task_id"], record["last_refusal"]) == ("admitting", first, "budget")
    # A crash after the claim: the next start repeats the very same id, which the queue admits at most once.
    _earlier(boot, "queued")  # an earlier start's admission had landed: its row and its card
    boot.answers.append({"_admission_blocked": "duplicate_task_id"})
    assert boot.start() == "admitted" and boot.admitted[-1]["id"] == first
    assert boot.store[meeting.FIRST_MEETING_KEY]["state"] == "admitted"
    assert [row["outcome"] for row in boot.rows()] == ["refused", "admitted"]


@pytest.mark.parametrize("earlier, outcome", [
    ("queued", "admitted"),
    ("cancelled", "admitted"), ("running_row_only", "admitted"), ("started_card_only", "admitted"),
    ("row_without_card", "unconfirmed"), ("card_without_row", "unconfirmed"),
    ("nothing", "unconfirmed"), ("pending_seed", "unconfirmed"), ("ended_unproven", "unconfirmed"),
    ("another_press", "unconfirmed"), ("another_card", "unconfirmed"),
])
def test_an_unconfirmed_admission_keeps_its_id_and_a_duplicate_settles_only_on_its_own_data(boot, earlier, outcome):
    """#2799: an admission whose saved outcome is unknown is neither admitted nor refused: the claim keeps its id with
    no refusal, and the next start admits that same id. The queue's duplicate settles ``admitted`` only on this
    press's own data: its row and its card both of this press (its time included), and the card confirming it, by the
    admission's accepted receipt (with its row, or ended) or by the recorded start. A saved row without its card, a
    card without its row, a control's pending seed, an end with neither, another press's row or card, or a bare id
    stays ``unconfirmed`` with that id: nothing retried, written or minted, no second id."""
    boot.answers.append({"_admission_uncertain": "its removal from the saved queue was not confirmed"})
    assert boot.start() == "unconfirmed"
    first = boot.admitted[-1]["id"]
    record = boot.store[meeting.FIRST_MEETING_KEY]
    assert (record["state"], record["task_id"], "last_refusal" in record) == ("admitting", first, False)
    _earlier(boot, earlier)
    boot.answers.append({"_admission_blocked": "duplicate_task_id"})
    assert boot.start() == outcome
    assert [task["id"] for task in boot.admitted] == [first, first]  # the same id, never a second
    record = boot.store[meeting.FIRST_MEETING_KEY]
    assert (record["state"], record["task_id"]) == ("admitted" if outcome == "admitted" else "admitting", first)
    assert [row["outcome"] for row in boot.rows()] == ["unconfirmed", outcome]


@pytest.mark.parametrize("earlier, outcome", [("queued", "admitted"), ("nothing", "refused"),
                                             ("row_without_card", "unconfirmed"), ("pending_seed", "unconfirmed")])
def test_at_a_restart_cutoff_a_held_id_keeps_its_proven_admission_and_a_fresh_id_is_refused(boot, earlier, outcome):
    """#2799: a Restart's cutoff refuses before the queue looks the id up. A fresh id is refused at once. For the id an
    earlier start holds, that start's own proven admission (``_earlier_admission_unproven``) settles ``admitted``;
    a partial record stays unconfirmed. With neither row nor card the new attempt was refused; it keeps its id."""
    boot.answers.append({"_admission_blocked": "restart_intake_closed"})
    assert boot.start() == "refused"
    first = boot.admitted[-1]["id"]
    record = boot.store[meeting.FIRST_MEETING_KEY]
    assert (record["state"], record["task_id"], record["last_refusal"]) == ("admitting", first, "restart_intake_closed")
    _earlier(boot, earlier)  # what an earlier start of this id left: its accepted admission, or nothing
    boot.answers.append({"_admission_blocked": "restart_intake_closed"})
    assert boot.start() == outcome and [task["id"] for task in boot.admitted] == [first, first]
    record = boot.store[meeting.FIRST_MEETING_KEY]
    assert (record["state"], record["task_id"]) == ("admitted" if outcome == "admitted" else "admitting", first)
    assert [row["outcome"] for row in boot.rows()] == ["refused", outcome]


def test_a_failed_id_lookup_refuses_a_fresh_id_and_leaves_a_held_one_unconfirmed(boot, monkeypatch, caplog):
    """#2799: an ordinary read error in the queue's own uniqueness check (``task_id_lookup_failed``) refuses a fresh id,
    which nothing can hold yet. For the id an earlier start holds, whose admission it could not read, the start is
    ``unconfirmed``: that id kept, no refusal of its own, nothing queued."""
    from ouroboros.task_results import new_task_id
    from supervisor import queue
    from tests._store_shared import unreadable_result

    minted, real = new_task_id(), boot.real_enqueue
    monkeypatch.setattr(meeting, "new_task_id", lambda: minted)
    monkeypatch.setattr(queue, "DRIVE_ROOT", boot.root)
    monkeypatch.setattr(queue, "enqueue_with_admission_receipt",
                        lambda task, **kwargs: boot.admitted.append(task) or real(task, **kwargs))
    unreadable_result(monkeypatch, minted, root=boot.root)
    assert boot.start() == "refused"  # a fresh id: this call added nothing and nothing earlier can hold it
    assert boot.start() == "unconfirmed"  # the held id: its earlier start's admission could not be read
    record = boot.store[meeting.FIRST_MEETING_KEY]
    assert (record["state"], record["task_id"], record["last_refusal"]) == (  # the fresh start's refusal, unchanged
        "admitting", minted, "task_id_lookup_failed")
    assert [task["id"] for task in boot.admitted] == [minted, minted] and queue.PENDING == []
    assert [(row["outcome"], row["reason"]) for row in boot.rows()] == [
        ("refused", "task_id_lookup_failed"), ("unconfirmed", "the earlier start's id could not be looked up")]
    assert f"simulated unreadable row: {minted}" in caplog.text  # the store's own read failed


def test_first_meeting_after_restart_cutoff_reuses_its_id_at_next_start(boot, monkeypatch):
    """#2799: the owner's ordinary Restart takes its list (``queue.RETURNS_NAMED``) with no agent restart pending. A
    meeting admitted after that would only wait held after the Restart while its record said ``admitted``, so the
    queue refuses it before its row is appended (``restart_intake_closed``): nothing queued or written, and the
    record keeps ``admitting`` with that id. A rebind in the same process keeps that list, so a start there is refused
    again (nothing earlier proves this id); the next start, in a new process whose list is not taken, admits it."""
    from ouroboros.server_restart import agent_restart_pending
    from ouroboros.task_results import load_task_result
    from tests._budget_pause_exact_helpers import _idle_worker, _install_queue

    queue, _, workers = _install_queue(boot.root, monkeypatch)
    _idle_worker(workers, [])  # admission sees a staffed pool; no worker process is started
    monkeypatch.setattr(queue, "enqueue_with_admission_receipt", boot.real_enqueue)
    assert queue.name_queue_returns(door="owner_restart") == []
    assert not agent_restart_pending()
    assert boot.start() == "refused"
    record = boot.store[meeting.FIRST_MEETING_KEY]
    tid = record["task_id"]
    assert tid and (record["state"], record["last_refusal"]) == ("admitting", "restart_intake_closed")
    assert not queue.PENDING and not queue.DURABLE_ADMISSIONS and load_task_result(boot.root, tid) is None
    queue.init_queue_refs(workers.PENDING, workers.RUNNING, workers.QUEUE_SEQ_COUNTER_REF)  # a rebind, same process
    assert boot.start() == "refused" and queue.RETURNS_NAMED == {"door": "owner_restart"} and not queue.PENDING
    assert boot.store[meeting.FIRST_MEETING_KEY]["task_id"] == tid and load_task_result(boot.root, tid) is None
    monkeypatch.setattr(queue, "RETURNS_NAMED", {})  # the next start is a new process: it starts open
    assert boot.start() == "admitted", boot.rows()[-1].get("reason")
    [row] = queue.PENDING
    [saved] = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))["pending"]
    card = load_task_result(boot.root, tid)
    assert row["id"] == saved["task"]["id"] == boot.store[meeting.FIRST_MEETING_KEY]["task_id"] == tid
    assert card["description"] == row["text"] == meeting.objective(PRESSED)
    assert card["host_admission"]["status"] == "accepted" and not workers.RUNNING
    assert boot.start() == "none" and queue.PENDING == [row]
    assert [event["outcome"] for event in boot.rows() if event.get("type") == "first_meeting"] == [
        "refused", "refused", "admitted"]


def _earlier(boot, earlier):
    """What an earlier start of this meeting left: its queue row (queued or running) and its card as each state has it:
    the admission's accepted receipt (``_host_receipt``), a control's ``pending`` seed, a recorded start, or neither;
    or a row and card of another press of the same control (its own time). Each proof of a start also stands alone: its
    running row without any card (``running_row_only``), or an ended card recording its start without any receipt or
    row (``started_card_only``)."""
    from ouroboros.task_results import write_task_result
    from supervisor import queue

    task = dict(boot.admitted[-1])
    other = {**task["metadata"], "ui_control": {"name": meeting.CONTROL, "pressed_at": "2026-11-20T09:00:00+00:00"}}
    if earlier == "another_press":
        task["metadata"] = other
    if earlier in ("queued", "row_without_card", "pending_seed", "another_press", "another_card"):
        queue.PENDING.append(task)
    elif earlier == "running_row_only":
        queue.RUNNING[task["id"]] = {"task": task, "attempt": 1}
    if earlier in ("row_without_card", "running_row_only", "nothing"):
        return
    status = "cancelled" if earlier in ("ended_unproven", "started_card_only", "cancelled") else "scheduled"
    receipt = {"token": "an-earlier-admission", "status": "pending" if earlier == "pending_seed" else "accepted"}
    fields = {} if earlier in ("ended_unproven", "started_card_only") else {"host_admission": receipt}
    if earlier == "started_card_only":
        fields["started_at"] = "2026-11-21T10:48:00+00:00"
    write_task_result(boot.root, task["id"], status, chat_id=task["chat_id"],
                      metadata=other if earlier == "another_card" else task["metadata"], **fields)
