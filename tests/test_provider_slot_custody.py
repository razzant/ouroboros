"""The physical sender retains capacity after its logical receiver leaves."""
import threading
import time

import pytest

from ouroboros import model_concurrency as mc, owner_pause
from ouroboros.net_transport import note_send_fact
from tests.test_model_concurrency import ROUTE, _records, _until
from tests.test_pause_model_receiver import _call, scope as scope
from tests._usage_store_testing import attempt_rows_in_start_order

# Holders below take the same model key as the wrapped physical send (ROUTE names no
# usage_model), so they contend for that model's slots on this route.



def test_abandoned_receiver_does_not_release_physical_slot(tmp_path, monkeypatch, scope):
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    sent, release = threading.Event(), threading.Event()
    outcome = {}

    def send():
        sent.set()
        assert release.wait(60)
        note_send_fact("response_started", True)  # what this sender's transport sees once its receiver has left
        return {"choices": [{"message": {"content": "late answer"}}]}

    thread, _owner = _call(tmp_path, scope, mc.limit_physical_send(ROUTE, send), outcome)
    try:
        assert sent.wait(30)
        assert len(_records(tmp_path, "slot")) == 1
        owner_pause.install_fence(tmp_path, "root", request_id="pause")
        _until(lambda: "returned_at" in outcome)
        assert getattr(outcome["error"], "receiver_abandoned", False)
        assert len(_records(tmp_path, "slot")) == 1
        with pytest.raises(mc.ModelSlotTimeout):
            with mc.model_call_slot("", route=ROUTE, deadline_ts=0):
                pytest.fail("receiver abandonment released a live sender's slot")
    finally:
        release.set()
        thread.join(30)
        assert not thread.is_alive()
    _until(lambda: not _records(tmp_path, "slot"))
    _until(lambda: attempt_rows_in_start_order(tmp_path)[0]["state"] == "settled")
    [late] = attempt_rows_in_start_order(tmp_path)
    assert late["response_started"] is True and late["queue_ms"] >= 0
    with mc.model_call_slot("", route=ROUTE):
        assert len(_records(tmp_path, "slot")) == 1
    assert not _records(tmp_path, "slot")


def test_capacity_timeout_records_no_dispatch_then_a_free_slot_sends(tmp_path, monkeypatch, scope):
    from ouroboros import usage_accounting as ua
    from tests.test_pause_model_receiver import _request, _extract

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    sends = []
    wrapped = mc.limit_physical_send(ROUTE, lambda: sends.append(True) or {"answer": "ok"})
    with ua.usage_scope(scope):
        with mc.model_call_slot("", route=ROUTE):
            with mc.model_call_scope("waiting", deadline_ts=0):
                with pytest.raises(mc.ModelSlotTimeout) as refusal:
                    ua.execute_physical_attempt(_request(), wrapped, extractor=_extract)
            assert refusal.value.physical_attempt_capture.state == "released"
            assert sends == []
        assert ua.execute_physical_attempt(_request(), wrapped, extractor=_extract) == {"answer": "ok"}
    assert sends == [True]
    refused, sent = attempt_rows_in_start_order(tmp_path)
    assert (refused["state"], sent["state"]) == ("released", "settled")
    assert refused["queue_ms"] >= 0 and sent["queue_ms"] >= 0  # a refused wait too


def test_a_wait_in_line_is_the_attempts_own_and_not_its_sends_time(tmp_path, monkeypatch, scope):
    """The row tells the line from the exchange: ``queue_ms`` holds the wait for the slot, ``duration_ms`` the send."""
    from ouroboros._usage_response import stamp_physical_timing

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")

    outcome, took = {}, []

    def send():
        began, reply = time.monotonic(), {"answer": "ok"}
        stamp_physical_timing(reply, began)
        took.append(round((time.monotonic() - began) * 1000))
        return reply

    with mc.model_call_slot("", route=ROUTE):
        thread, _owner = _call(tmp_path, scope, mc.limit_physical_send(ROUTE, send), outcome, abandonable=False)
        _until(lambda: bool(_records(tmp_path, "ticket")))
        time.sleep(0.6)
    thread.join(30)
    assert outcome["result"]["answer"] == "ok"
    [row] = attempt_rows_in_start_order(tmp_path)
    assert row["state"] == "settled" and row["queue_ms"] >= 600
    assert row["duration_ms"] <= took[0]  # the send's own time, however slow this computer: no wait is in it


@pytest.mark.parametrize("ending, word", [("pause", "owner_pause"), ("unreadable", "owner_pause_authority_unreadable")])
def test_owner_pause_cancels_a_queued_sender_before_physical_dispatch(tmp_path, monkeypatch, scope, ending, word):
    """A sender handed off while the fence was readable waits in line for the occupied slot. A Pause ends its admission
    before dispatch; so does a fence that turns unreadable meanwhile, under its own word: an authority the host could
    not read is no owner Pause (``model_concurrency._Waiter.remaining``)."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    sends, outcome = [], {}
    wrapped = mc.limit_physical_send(ROUTE, lambda: sends.append(True) or {"answer": "ok"})
    read_fence = owner_pause.read_fence
    with mc.model_call_slot("", route=ROUTE):
        thread, _owner = _call(tmp_path, scope, wrapped, outcome, abandonable=False)
        try:
            _until(lambda: bool(_records(tmp_path, "ticket")))
            if ending == "pause":
                owner_pause.install_fence(tmp_path, "root", request_id="queued-pause")
            else:
                monkeypatch.setattr(owner_pause, "read_fence", lambda *_a, **_k: (_ for _ in ()).throw(OSError("unreadable")))
            _until(lambda: "returned_at" in outcome)
            assert getattr(outcome["error"], "control_reason", "") == word
            assert not sends and not _records(tmp_path, "ticket")
            assert len(_records(tmp_path, "slot")) == 1
            assert attempt_rows_in_start_order(tmp_path)[0]["state"] == "released"
        finally:
            thread.join(30)
            assert not thread.is_alive()
    if ending == "pause":
        owner_pause.release_fence(tmp_path, "root", reason="test_resume")
    else:
        monkeypatch.setattr(owner_pause, "read_fence", read_fence)
    resumed = {}
    thread, _owner = _call(tmp_path, scope, wrapped, resumed, abandonable=False)
    thread.join(30)
    assert not thread.is_alive()
    assert resumed.get("result") == {"answer": "ok"} and sends == [True]
    assert [row["state"] for row in attempt_rows_in_start_order(tmp_path)] == ["released", "settled"]
