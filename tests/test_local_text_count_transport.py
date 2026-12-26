"""The optional fragment count's transport: batches within the server's limits, a busy engine answered at once, and
an observation that may never stand between a prepared local candidate and its send."""
import json
from types import SimpleNamespace

import pytest

from ouroboros import local_index_form as lif
from ouroboros import local_model_server as server

PID, PORT, WINDOW, CALIBRATION = 4242, 7817, 80_000, "a" * 64


def evidence():
    return {"confirmed": True, "source": "published_server_arguments", "process_id": PID, "port": PORT,
            "context_window": WINDOW}


class Answer:
    """What the owned server answers one ``/extras/count_text`` call with."""

    def __init__(self, texts, *, supported=True, process_id=PID, reason=None, context_window=WINDOW):
        self.status_code = 200
        body = {"supported": supported, "input_is_exact": supported,
                "counts": [len(text) for text in texts] if supported else None,
                "context_window": context_window if supported else None, "process_id": process_id,
                "native_input_sha256": server.text_fingerprint(texts), "reason": reason,
                "calibration_identity": CALIBRATION}
        self._body = body

    def json(self):
        return json.loads(json.dumps(self._body))


class Session:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []
        self.trust_env = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def post(self, url, *, json, timeout, allow_redirects):
        assert url == f"http://127.0.0.1:{PORT}{server.COUNT_TEXT_PATH}" and timeout == 5.0 and not allow_redirects
        assert self.trust_env is False  # owned loopback never uses an external proxy
        self.calls.append(list(json["texts"]))
        return self.answers.pop(0)


def counts(monkeypatch, texts, answers):
    import requests

    from ouroboros import local_model

    session = Session(answers)
    monkeypatch.setattr(requests, "Session", lambda: session)
    monkeypatch.setattr(local_model, "local_dispatch_port", lambda: PORT)
    manager = SimpleNamespace(serving_context_evidence=lambda **_kw: evidence(), _measurement_route=True)
    return server.request_text_counts(manager, texts), session


def test_batches_stay_within_both_server_limits_and_keep_the_order():
    texts = [f"text {n}" for n in range(70)]
    batches = list(server.count_text_batches(texts))
    assert [len(batch) for batch in batches] == [32, 32, 6]
    assert [text for batch in batches for text in batch] == texts
    assert all(len(batch) <= server.COUNT_TEXT_MAX_TEXTS for batch in batches)
    heavy = ["a" * 3_000_000, "b" * 2_000_000, "c"]
    assert list(server.count_text_batches(heavy)) == [heavy[:1], heavy[1:]]  # characters, not only texts
    assert list(server.count_text_batches(["x" * 4_000_001])) == [["x" * 4_000_001]]  # never cut in pieces
    assert list(server.count_text_batches([])) == []


def test_more_fragments_than_one_call_are_counted_in_several_calls_bound_to_all_of_them(monkeypatch):
    from ouroboros import route_choice

    monkeypatch.setattr(route_choice, "route_settings_view",
                        lambda: pytest.fail("an ordinary count must not check model-routing settings"))
    texts = [f"text {n}" for n in range(70)]
    result, session = counts(monkeypatch, texts, [Answer(batch) for batch in server.count_text_batches(texts)])
    assert session.calls == [texts[:32], texts[32:64], texts[64:]]
    assert result == {"supported": True, "input_is_exact": True, "counts": [len(text) for text in texts],
                      "context_window": WINDOW, "process_id": PID, "reason": None,
                      "native_input_sha256": server.text_fingerprint(texts), "calibration_identity": CALIBRATION}
    assert sum(len(batch) for batch in session.calls) == len(texts)  # each fragment tokenized once


def test_a_busy_engine_ends_the_count_with_its_refusal_and_no_further_call(monkeypatch):
    texts = [f"text {n}" for n in range(70)]
    result, session = counts(monkeypatch, texts, [Answer(texts[:32]),
        Answer(texts[32:64], supported=False, reason=server.COUNT_TEXT_BUSY)])
    assert session.calls == [texts[:32], texts[32:64]]  # no partial prices and no third call
    assert (result["supported"], result["counts"], result["reason"]) == (False, None, server.COUNT_TEXT_BUSY)
    assert result["native_input_sha256"] == server.text_fingerprint(texts)


def test_an_oversized_single_text_is_refused_as_the_server_refuses_it(monkeypatch):
    texts = ["short", "x" * 4_000_001]
    result, session = counts(monkeypatch, texts, [Answer(texts[:1]), Answer(texts[1:], supported=False,
                                                                 reason="text_count_refused")])
    assert session.calls == [texts[:1], texts[1:]]
    assert (result["supported"], result["counts"], result["reason"]) == (False, None, "text_count_refused")
    assert result["native_input_sha256"] == server.text_fingerprint(texts)


def test_per_call_limits_do_not_impose_a_limit_on_the_number_of_calls(monkeypatch):
    texts = [f"text {n}" for n in range(257)]
    batches = list(server.count_text_batches(texts))
    result, session = counts(monkeypatch, texts, [Answer(batch) for batch in batches])
    assert len(session.calls) == 9 and session.calls == batches
    assert result["supported"] and result["counts"] == [len(text) for text in texts]
    assert result["native_input_sha256"] == server.text_fingerprint(texts)


@pytest.mark.parametrize("change", [{"process_id": PID + 1}, {"calibration_identity": "b" * 64},
                                    {"context_window": WINDOW + 1}])
def test_a_later_call_from_a_different_model_binding_is_not_reused(monkeypatch, change):
    texts = [f"text {n}" for n in range(40)]
    second = Answer(texts[32:])
    second._body.update(change)
    result, session = counts(monkeypatch, texts, [Answer(texts[:32]), second])
    assert len(session.calls) == 2
    assert (result["supported"], result["counts"], result["reason"]) == (False, None, "measurement_route_changed")


def test_short_and_long_batches_cannot_cancel_each_other_out(monkeypatch):
    texts = [f"text {n}" for n in range(40)]
    first, second = Answer(texts[:32]), Answer(texts[32:])
    second._body["counts"].insert(0, first._body["counts"].pop())
    result, session = counts(monkeypatch, texts, [first, second])
    assert session.calls == [texts[:32]]
    assert (result["supported"], result["counts"], result["reason"]) == (False, None, "text_count_failed:malformed_counts")


def test_a_missing_endpoint_is_not_a_busy_engine(monkeypatch):
    answer = Answer(["one"])
    answer.status_code = 404
    result, session = counts(monkeypatch, ["one"], [answer])
    assert session.calls == [["one"]]
    assert (result["supported"], result["counts"], result["reason"]) == (False, None, "measurement_unavailable")


def _observed_send(monkeypatch, candidate, *, exact=1234, main_check_fails=False, extra_source=()):
    """``_chat_local`` with its accounting stages stood in: what is real is the order of the optional observation,
    the main check and the send."""
    from ouroboros import llm_local

    host, work = "HOST\n\nidentity text\n\ndesign text", "the work"
    price = lif.StartPrice(lif._schema_key(None), 100, {
        "identity": ("identity text", "d1", 3, 3), "design_bible": ("design text", "d2", 3, 3),
        "work": (work, "d3", 2, 2)}, "7", {}, lif._calibration_key(CALIBRATION, {}))
    seen = []
    request = SimpleNamespace(prompt_tokens_exact=exact,
                              physical_context=SimpleNamespace(dispatch_account="local-instance:7"),
                              candidate_raw_sha256="sha")
    monkeypatch.setattr(llm_local, "_attempt_request", lambda target, payload, source: request)
    monkeypatch.setattr(llm_local, "_candidate_before_dispatch",
                        lambda candidate, request: (lambda reservation: seen.append("checked")))
    monkeypatch.setattr(llm_local, "limit_physical_send", lambda target, send: send)
    monkeypatch.setattr(llm_local, "note_accepted", lambda *args: None)
    monkeypatch.setattr(llm_local, "ordinary_accepted", lambda *args: None)

    def execute(request, send, before):
        before(None)  # the main check: an instance that changed, a candidate that moved, a refused admission
        if main_check_fails:
            raise RuntimeError("main check refused")
        seen.append("sent")
        return SimpleNamespace(model_dump=lambda: {"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                                   "usage": {"prompt_tokens": 5}})

    monkeypatch.setattr(llm_local, "_execute_candidate", execute)
    client = SimpleNamespace(base_url="http://127.0.0.1:7817/v1", timeout=None,
                             chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: seen.append("sent"))))

    from ouroboros.llm import LLMClient

    class Lane(LLMClient):
        def _get_local_client(self):
            return client

    lane = object.__new__(Lane)
    target = {"provider": "local", "usage_model": "local-model", "local_input_measurement":
              {"calibration_identity": CALIBRATION}}
    monkeypatch.setattr(lane, "_prepared_local_candidate", lambda *args, **kwargs: (target, candidate))
    source = [{"role": "system", "content": host}, {"role": "user", "content": work}, *extra_source]
    with lif.capture_start_price(lambda: SimpleNamespace(start_index_forms=price)) as found:
        try:
            message, usage = lane._chat_local(source, None, 64, "auto")
            return message, usage, seen, found, None
        except Exception as exc:  # noqa: BLE001
            return None, None, seen, found, exc


def _candidate(host, work, *, content=None):
    return {"model": "local-model", "messages": [{"role": "system", "content": host},
                                                 {"role": "user", "content": work if content is None else content}]}


HOST, WORK = "HOST\n\nidentity text\n\ndesign text", "the work"


def test_a_priced_text_form_is_observed_and_sent(monkeypatch):
    message, _usage, seen, found, error = _observed_send(monkeypatch, _candidate(HOST, WORK))
    assert error is None and message["content"] == "ok"
    assert seen == ["checked", "sent"] and len(found) == 1  # the accepted payload teaches the next start


def test_a_late_owner_row_is_sent_but_does_not_teach_the_planned_frame(monkeypatch):
    from ouroboros.context_budget import OWNER_WORDS_KIND, bound_host_row
    from ouroboros.send_clock import CLOCK_ROW_NAME

    clock = bound_host_row(CLOCK_ROW_NAME, "a typed clock")
    owner = bound_host_row(OWNER_WORDS_KIND, "A consequential correction." * 200)
    candidate = _candidate(HOST, WORK)
    candidate["messages"].extend({"role": row["role"], "content": row["content"]} for row in (clock, owner))
    message, _usage, seen, found, error = _observed_send(monkeypatch, candidate, extra_source=(clock, owner))
    assert error is None and message["content"] == "ok"
    assert seen == ["checked", "sent"] and not found


@pytest.mark.parametrize("form", ["non_priced", "image_block"])
def test_a_non_priced_or_non_text_form_is_sent_without_an_observation(monkeypatch, form):
    """Both are already covered inside the hook: a request with no exact count returns before it reads the payload,
    and content that is not text leaves no visible row to match."""
    candidate = _candidate(HOST, WORK, content=([{"type": "image_url", "image_url": {"url": "x"}}]
                                                if form == "image_block" else None))
    message, _usage, seen, found, error = _observed_send(monkeypatch, candidate, exact=None if form == "non_priced" else 1234)
    assert error is None and message["content"] == "ok"
    assert seen == ["checked", "sent"] and found == {}


def test_a_form_the_observer_cannot_read_never_stands_between_the_candidate_and_its_send(monkeypatch):
    """A text block without its text makes the observer raise; the optional evidence is skipped and the send is
    checked and made exactly as it would be without an observer."""
    candidate = _candidate(HOST, WORK, content=[{"type": "text"}])
    message, _usage, seen, found, error = _observed_send(monkeypatch, candidate)
    assert error is None and message["content"] == "ok"
    assert seen == ["checked", "sent"] and found == {}


def test_a_failed_main_check_is_never_bypassed_by_the_observer(monkeypatch):
    _message, _usage, seen, found, error = _observed_send(monkeypatch, _candidate(HOST, WORK), main_check_fails=True)
    assert isinstance(error, RuntimeError) and str(error) == "main check refused"
    assert seen == ["checked"] and len(found) == 1  # observed, then refused: nothing was sent
