"""Source-addressed first show of tool results (owner Q4, Lane A).

The Main loop no longer cuts a tool result at a per-tool character cap. A batch
is delivered as one candidate-aware projection: every result is measured whole
inside the round's real transcript, and when the frame cannot hold the batch
each result keeps its complete text as an exact readable source while the model
sees a head+tail view with exact ranges, the typed facts and the source
address. Requested forms spend the frame's free room; unasked bodies share
the eighth, with successful file pages using spare window room on first show.
No tool-name or path exemption; no invented cap when the frame is unknown.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
import math
from types import SimpleNamespace

import pytest

from ouroboros import artifacts
from ouroboros.context_budget import RECLAIM_LOW_WATER_DIVISOR
from ouroboros.loop_tool_execution import handle_tool_calls
from ouroboros.tool_capabilities import (
    DEFAULT_TOOL_RESULT_LIMIT,
    TOOL_RESULT_LIMITS,
    requested_result_view,
    tool_result_limit,
)
from ouroboros.tool_result_delivery import (
    FULL_SOURCE_MARKER,
    FULL_SOURCE_UNAVAILABLE,
    PAGE_CUT_NOTICE,
    PAGE_CUT_UNSAVED,
    RESULT_VIEW_BASIS,
    RESULT_VIEW_MARKER,
    project_tool_result_batch,
    render_result_view,
    split_allowance,
)
from ouroboros.tools.core import _read_file
from ouroboros.tools.core_file_tools import _render_line_slice
from ouroboros.tools.tool_result import ToolResult
from tests._tool_result_delivery_shared import deliver as _deliver, delivery_ctx as _ctx, measured_fit, result_row as _row


# --- fixtures and helpers -------------------------------------------------

def _marker_json(content: str, marker: str):
    for line in content.split("\n"):
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    raise AssertionError(f"{marker} missing from delivered content")


def _view_json(content):
    return _marker_json(content, RESULT_VIEW_MARKER)


def _source_ref(content):
    return _marker_json(content, FULL_SOURCE_MARKER)


def _shown_chars(view) -> int:
    return sum(hi - lo for lo, hi in view["shown_ranges"])


def _source_dir(tmp_path, task_id):
    return tmp_path / "task_results" / "artifacts" / task_id / "source_handles"


# --- the shared allowance -------------------------------------------------

def test_parallel_giants_share_one_measured_allowance_and_no_result_is_starved(tmp_path):
    """Three parallel giants and a small fourth result in one round: the batch is
    projected ONCE under the measured frame, the giants share the unsolicited
    eighth, every one of them keeps its minimum (envelope, status, source) plus a
    head and a tail, and the last result is delivered whole and byte-identical."""
    ctx = _ctx(tmp_path)
    giants = [(f"g{i}", f"G{i} head\n" + str(i) * 300_000 + f"\nG{i} TAIL") for i in range(3)]
    rows = [_row(cid, "run_command", text, args={"cmd": ["x"]}, meta={"status": "ok", "exit_code": 0})
            for cid, text in giants]
    rows.append(_row("last", "run_command", "final small result",
                     args={"cmd": ["y"]}, meta={"status": "ok", "exit_code": 0}))
    calls = []
    window, reserve = 40_000, 4_000
    messages, trace = _deliver(ctx, rows, measured_fit(window=window, reserve=reserve, calls=calls))

    receipt = trace["tool_result_delivery"][0]
    assert receipt["status"] == "projected" and receipt["boundary_tokens"] == window
    eighth = math.ceil(window / RECLAIM_LOW_WATER_DIVISOR)
    assert receipt["unsolicited_allowance_tokens"] == min(receipt["free_tokens"], eighth) == eighth
    # The final candidate (the whole transcript plus the delivered batch) is under the bound.
    assert calls[-1]["estimated_input_tokens"] + reserve <= window
    assert receipt["measurements"] >= 3  # whole, minimum, and at least one projected frame

    assert messages[3]["content"] == "final small result"
    assert "result_partial" not in trace["tool_calls"][3]
    total_shown = 0
    for i, (cid, text) in enumerate(giants):
        content = messages[i]["content"]
        row = trace["tool_calls"][i]
        view = _view_json(content)
        assert row["result_partial"] is True and row["result_source_status"] == "ready"
        assert f"G{i} head" in content and f"G{i} TAIL" in content
        (h0, h1), (t0, t1) = view["shown_ranges"]
        assert h0 == 0 and 0 < h1 < t0 < t1 == view["complete_chars"] == len(text)
        assert view["omitted_ranges"] == [[h1, t0]] and view["range_basis"] == RESULT_VIEW_BASIS
        assert view["complete_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert view["facts"] == {"is_error": False, "status": "ok", "exit_code": 0}
        ref = _source_ref(content)
        assert row["result_source_ref"] == ref and row["result_source_view"]["source_status"] == "ready"
        assert artifacts.read_actor_source_bytes(tmp_path, ctx.task_id, ref).decode("utf-8") == text
        assert "Do not rerun this tool to recover omitted output" in content
        total_shown += _shown_chars(view)
    # The unsolicited bodies together stay inside the eighth (conservative: the
    # per-char rate below is at most the projection's own rate).
    rate = (receipt["whole_tokens"] - receipt["minimum_tokens"]) / sum(len(t) for _, t in giants)
    assert total_shown * rate <= eighth
    # Each giant kept a comparable share: no first-come-first-served starvation.
    shares = [_shown_chars(_view_json(messages[i]["content"])) for i in range(3)]
    assert max(shares) - min(shares) <= 2
    assert len(receipt["partial"]) == 3 and {p["tool_call_id"] for p in receipt["partial"]} == {"g0", "g1", "g2"}


def test_requested_head_tail_spends_free_room_while_unsolicited_shares_the_eighth(tmp_path):
    ctx = _ctx(tmp_path)
    text = "H" * 100_000 + "\nMIDDLE\n" + "T" * 100_000
    rows = [
        _row("asked", "run_command", text,
             args={"cmd": ["a"], "view_head_chars": 30_000, "view_tail_chars": 10_000}),
        _row("plain", "run_command", text, args={"cmd": ["b"]}),
    ]
    messages, trace = _deliver(ctx, rows, measured_fit(window=60_000, reserve=2_000))
    receipt = trace["tool_result_delivery"][0]
    assert receipt["status"] == "projected"
    asked, plain = (_view_json(m["content"]) for m in messages)
    assert asked["shown_ranges"] == [[0, 30_000], [len(text) - 10_000, len(text)]]
    assert trace["tool_calls"][0]["result_source_view"]["requested"] is True
    assert trace["tool_calls"][1]["result_source_view"]["requested"] is False
    # The requested 40,000 chars exceed the unsolicited eighth, which bounds the
    # plain result; the plain head and tail split the allowance evenly.
    assert _shown_chars(plain) < 40_000
    (p0, p1), (q0, q1) = plain["shown_ranges"]
    assert p0 == 0 and q1 == len(text) and abs((p1 - p0) - (q1 - q0)) <= 1
    assert "MIDDLE" not in messages[1]["content"]


@pytest.mark.parametrize("window,target,reserve,part,multiple", [
    (100_000, 85_000, 8_192, 60_000, False),
    (100_000, 85_000, 8_192, 60_000, True),
    (40_000, 85_000, 8_192, 60_000, True),
], ids=["nano", "multiple-forms", "physical-nonfit"])
def test_only_requested_content_over_the_window_can_shrink_a_chosen_form(
        tmp_path, window, target, reserve, part, multiple):
    """Escaped ends and a plain omitted middle misprice the unasked log initially.

    The corrective pass must use the measured request with minimum unasked
    envelopes for both shrink eligibility and the cost of the bodies it cuts.
    """
    ctx = _ctx(tmp_path)
    owner = {"role": "user", "content": "Keep the API unchanged."}
    ctx._pending_owner_dialogue = [dict(owner)]
    text = "\\" * part + "x" * 1_000_000 + "\\" * part
    rows = [_row("asked", "run_command", text,
                 args={"cmd": ["tool"], "view_head_chars": part, "view_tail_chars": part}),
            _row("unasked", "run_command", "z" * 400_000, args={"cmd": ["tool"]}),
            _row("tiny", "run_command", "ok\r\n", args={"cmd": ["tool"]})]
    page = "plain page\n" * 600
    if multiple:
        rows.append(_row("page", "read_file", page, args={"path": "m.py", "max_lines": 600}))
        rows.append(_row("tail", "run_command", "x" * 100_000 + '\t"' * 4_000,
                         args={"cmd": ["tool"], "view_tail_chars": 8_000}))
    calls = []
    fit = measured_fit(window=window, target=target, reserve=reserve, calls=calls)
    messages, trace = _deliver(ctx, rows, fit)
    receipt = trace["tool_result_delivery"][0]
    assert len(calls) == receipt["measurements"] <= 21  # same bounded measurement pass
    assert all(call["response_reserve_tokens"] == reserve for call in calls)
    by_id = {row.get("tool_call_id"): row for row in messages}
    chosen_fits = window is None or receipt["chosen_body_tokens"]["asked"] + reserve <= window
    expected = [[0, part], [len(text) - part, len(text)]]
    assert (_view_json(by_id["asked"]["content"])["shown_ranges"] == expected) == chosen_fits
    if chosen_fits and multiple:
        assert by_id["page"]["content"] == page
        assert _view_json(by_id["tail"]["content"])["shown_ranges"] == [[100_000, 108_000]]
    assert by_id["tiny"]["content"] == "ok\r\n" and owner in messages
    assert receipt["reserve_tokens"] == reserve
    margin = 0
    assert receipt["requested_room_tokens"] == (None if window is None else
                                                  window - reserve - receipt["minimum_tokens"] - margin)
    assert receipt["unsolicited_body_tokens"] <= receipt["unsolicited_allowance_tokens"]
    if chosen_fits and receipt["chosen_tokens"] + reserve < target:
        assert receipt["unsolicited_body_tokens"] > 0  # correction still spends the available share
    if receipt["chosen_tokens"] + reserve > target and chosen_fits:
        assert receipt["unsolicited_body_tokens"] == 0
    sent = fit(messages, [])["estimated_input_tokens"] + reserve
    assert receipt["status"] == ("capacity_unknown" if window is None else "projected")
    assert window is None or sent <= window - margin
    for row in trace["tool_calls"]:
        if row.get("result_partial"):
            original = next(item["result"] for item in rows if item["tool_call_id"] == row["tool_call_id"])
            assert artifacts.read_actor_source_bytes(tmp_path, ctx.task_id, row["result_source_ref"]).decode() == original


def test_the_boundary_is_the_smallest_known_positive_bound_never_a_borrowed_one(tmp_path):
    ctx = _ctx(tmp_path)
    rows = [_row("r", "run_command", "x" * 400_000, args={"cmd": ["x"]})]
    # Only a target is known: it bounds. Only a window: it bounds. Both: the smaller.
    for kwargs, expected in (
        ({"target": 30_000}, 30_000),
        ({"window": 50_000}, 50_000),
        ({"window": 50_000, "target": 30_000}, 30_000),
        ({"window": 20_000, "target": 30_000}, 20_000),
    ):
        _messages, trace = _deliver(ctx, rows, measured_fit(reserve=1_000, **kwargs))
        receipt = trace["tool_result_delivery"][0]
        assert receipt["boundary_tokens"] == expected, kwargs
        assert receipt["reserve_tokens"] == 1_000
        assert receipt["unsolicited_allowance_tokens"] == min(
            receipt["free_tokens"], math.ceil(expected / RECLAIM_LOW_WATER_DIVISOR))


def test_unknown_frame_delivers_whole_discloses_and_writes_no_source(tmp_path):
    ctx = _ctx(tmp_path)
    full = "x" * 500_000
    rows = [_row("u", "run_command", full, args={"cmd": ["x"]})]
    messages, trace = _deliver(ctx, rows, measured_fit())  # neither window nor target known
    assert messages[0]["content"] == full
    assert "result_partial" not in trace["tool_calls"][0]
    receipt = trace["tool_result_delivery"][0]
    assert receipt["status"] == "capacity_unknown" and receipt["boundary_tokens"] is None
    assert not _source_dir(tmp_path, ctx.task_id).exists()
    # No callback at all (the unwired caller): whole, best effort, no receipt and no cap.
    messages2, trace2 = _deliver(ctx, rows, None)
    assert messages2[0]["content"] == full and "tool_result_delivery" not in trace2


def test_accepted_true_is_not_read_as_fit(tmp_path):
    """The measurement always says accepted=True (that flag is the measurement
    itself); the projection decides on the token arithmetic alone."""
    ctx = _ctx(tmp_path)
    calls = []
    rows = [_row("a", "run_command", "x" * 200_000, args={"cmd": ["x"]})]
    messages, trace = _deliver(ctx, rows, measured_fit(window=10_000, reserve=1_000, calls=calls))
    assert all(call["accepted"] is True for call in calls)
    assert trace["tool_calls"][0]["result_partial"] is True
    assert trace["tool_result_delivery"][0]["status"] == "projected"


def test_a_batch_that_fits_is_delivered_byte_identical_without_sources_or_receipt(tmp_path):
    ctx = _ctx(tmp_path)
    texts = ["short\r\nwindows\rlines", "exact " * 200, "{\"json\": true}"]
    rows = [_row(f"s{i}", "run_command", t, args={"cmd": ["x"]}) for i, t in enumerate(texts)]
    messages, trace = _deliver(ctx, rows, measured_fit(window=50_000, reserve=2_000))
    assert [m["content"] for m in messages] == texts  # raw bytes, newline forms included
    assert all("result_partial" not in row for row in trace["tool_calls"])
    assert "tool_result_delivery" not in trace
    assert not _source_dir(tmp_path, ctx.task_id).exists()


def test_a_batch_that_fills_the_window_exactly_is_a_fit_not_a_projection(tmp_path):
    """A chosen read at the last available token still takes the whole-fit path."""
    ctx = _ctx(tmp_path)
    body = "x" * 120_000
    reserve = 2_000

    def rows():
        # A CHOSEN form: the call named its range, so the produced body IS the
        # requested one (it may use the frame's free room, not the eighth).
        return [_row("chosen", "read_file", body, args={"path": "m.py", "max_lines": 600})]

    probe = []
    _messages, _trace = _deliver(ctx, rows(), measured_fit(reserve=reserve, calls=probe))
    whole = probe[0]["estimated_input_tokens"]  # the measured whole batch
    assert whole > 0
    for room, fits in ((1, True), (0, True), (-1, False)):
        messages, trace = _deliver(ctx, rows(), measured_fit(window=whole + reserve + room, reserve=reserve))
        if fits:
            assert "tool_result_delivery" not in trace, (room, trace)  # a fit leaves no receipt
            assert messages[0]["content"] == body, room  # and no cut
            assert all("result_partial" not in row for row in trace["tool_calls"]), room
        else:
            assert trace["tool_result_delivery"][0]["status"] != "complete", (room, trace)


# --- the envelope -----------------------------------------------------------

def test_source_write_failure_is_disclosed_without_any_readability_claim(tmp_path, monkeypatch):
    def _boom(*_a, **_k):
        raise OSError("disk full")
    monkeypatch.setattr(artifacts, "store_actor_source_bytes", _boom)
    ctx = _ctx(tmp_path)
    rows = [_row("f", "run_command", "x" * 200_000 + "\nTAIL", args={"cmd": ["x"]})]
    messages, trace = _deliver(ctx, rows, measured_fit(window=20_000, reserve=2_000))
    content = messages[0]["content"]
    assert FULL_SOURCE_UNAVAILABLE in content and FULL_SOURCE_MARKER not in content
    assert "exact source persistence failed" in content and "TAIL" in content
    view = _view_json(content)
    assert "read_omitted" not in view and view["omitted_ranges"]
    row = trace["tool_calls"][0]
    assert row["result_partial"] is True and row["result_source_ref"] == {}
    assert row["result_source_status"] == "source_unavailable"
    assert row["result_source_view"]["source_status"] == "source_unavailable"


def test_failed_command_keeps_status_exit_code_and_tail_outside_the_omitted_body(tmp_path):
    ctx = _ctx(tmp_path)
    text = "build started\n" + "." * 300_000 + "\nerror: linker failed\nexit 1"
    typed = ToolResult(status="error", code="TOOL_REPORTED_FAILURE", text=text,
                       meta={"exit_code": 1}, producer_text=text,
                       host_annotations=("[host] build exceeded the soft budget",))
    rows = [_row("fail", "run_command", text, args={"cmd": ["make"]}, is_error=True, typed=typed,
                 meta={"status": "error", "tool_result_status": "error",
                       "tool_result_code": "TOOL_REPORTED_FAILURE", "exit_code": 1, "signal": "SIGKILL"})]
    messages, trace = _deliver(ctx, rows, measured_fit(window=20_000, reserve=2_000))
    content = messages[0]["content"]
    view = _view_json(content)
    assert view["facts"] == {"is_error": True, "status": "error", "code": "TOOL_REPORTED_FAILURE",
                             "exit_code": 1, "signal": "SIGKILL"}
    assert content.startswith("build started\n") and "error: linker failed\nexit 1" in content
    row = trace["tool_calls"][0]
    assert row["is_error"] is True and row["result_partial"] is True
    # Host annotations and the producer text ride outside the omitted body.
    assert "[host] build exceeded the soft budget" in content
    assert row["host_annotations"] == ["[host] build exceeded the soft budget"]
    assert row["producer_source_ref"]["path"].startswith("source_handles/")
    assert artifacts.read_actor_source_bytes(tmp_path, ctx.task_id, row["producer_source_ref"]).decode("utf-8") == text


def test_small_whole_text_is_byte_identical_and_a_view_never_grows():
    text = "short result with \r\n windows newline"
    assert render_result_view(text, head_chars=0, tail_chars=0) == (text, None)
    assert render_result_view(text, head_chars=5, tail_chars=5) == (text, None)  # the envelope would grow it
    big = "x" * 5_000
    delivered, view = render_result_view(big, head_chars=100, tail_chars=100,
                                         source_ref={"root": "artifact_store", "path": "p.txt"})
    assert len(delivered) < len(big) and view["shown_ranges"] == [[0, 100], [4_900, 5_000]]
    assert view["omitted_ranges"] == [[100, 4_900]] and view["read_omitted"]["start_char"] == 100
    assert view["read_omitted"]["max_chars"] == 4_800 and view["read_omitted"]["path"] == "p.txt"
    assert render_result_view(big, head_chars=2_500, tail_chars=2_500) == (big, None)
    assert split_allowance(0, None, 10) == (0, 0) and split_allowance(10, None, 10) == (10, 0)
    assert split_allowance(7, None, 100) == (4, 3)
    assert split_allowance(100, (30, 10), 1_000) == (30, 10)  # a request that fits is honored exactly
    assert split_allowance(20, (30, 10), 1_000) == (15, 5)    # one that must shrink keeps its proportions


@pytest.mark.parametrize("window, explicit", [(None, True), (28_000, True), (28_000, False)],
                         ids=["unknown-explicit", "known-explicit", "known-automatic"])
def test_measured_frame_does_not_write_a_source_for_a_whole_render(tmp_path, monkeypatch, window, explicit):
    """A zero-width trial can already show whole bytes beside a cut needing a saved source."""
    store, writes, calls = artifacts.store_actor_source_bytes, [], []

    def track(*args, **kwargs):
        writes.append(kwargs["source_id"])
        return store(*args, **kwargs)

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", track)
    short = "é\r\n" * 130
    giant = "head\r\n" + "y" * 120_000 + "\rTAIL"
    batch = [_row("short", "run_command", short, args={"view_head_chars": 0} if explicit else {},
                  is_error=True, meta={"tool_result_status": "error", "exit_code": 17}),
             _row("giant", "run_command", giant, args={"view_head_chars": 8} if window is None else {})]
    rows, receipt = project_tool_result_batch(
        batch, [], [], drive_root=tmp_path, task_id="mixed", policy="measured_frame",
        fit_candidate=measured_fit(window=window, reserve=4_096, calls=calls),
    )
    assert writes == ["giant"] and [row["tool_call_id"] for row in rows] == ["short", "giant"]
    assert rows[0] == batch[0]
    messages = [{"role": "tool", "tool_call_id": row["tool_call_id"], "content": row["result"]} for row in rows]
    assert measured_fit(window=window, reserve=4_096)(messages, []) == receipt["fit"]
    assert len(calls) == receipt["measurements"]
    view = _view_json(rows[1]["result"])
    assert view["delivery"]["unasked_results"] == sum("view_head_chars" not in row["tool_args"] for row in batch)
    assert artifacts.read_actor_source_bytes(tmp_path, "mixed", rows[1]["result_source_ref"]) == giant.encode()
    (lo, hi), = view["omitted_ranges"]
    args = {k: v for k, v in view["read_omitted"].items() if k != "tool"}
    ctx = _ctx(tmp_path, "mixed")
    assert "y" * 100 in _read_file(ctx, **args)
    assert (ctx.last_read_view["source_start_char"], ctx.last_read_view["source_end_char"]) == (lo, hi)


@pytest.mark.parametrize("head", [2_400, 0], ids=["whole-at-requested-width", "zero-width-needs-source"])
def test_unknown_window_source_write_depends_on_requested_width(tmp_path, monkeypatch, head):
    store, writes = artifacts.store_actor_source_bytes, []

    def track(*args, **kwargs):
        writes.append(kwargs["source_id"])
        return store(*args, **kwargs)

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", track)
    text = "x" * 2_500
    row = _row("x", "run_command", text, args={"view_head_chars": head})
    (delivered,), receipt = project_tool_result_batch(
        [row], [], [], drive_root=tmp_path, task_id="exact-width", policy="measured_frame",
        fit_candidate=measured_fit(window=None),
    )
    assert receipt["status"] == "capacity_unknown"
    if head:
        # The marker costs more than the 100 omitted characters at this width.
        assert writes == [] and delivered == row and receipt["partial"] == []
    else:
        assert writes == ["x"] and delivered["result_partial"] is True
        assert _view_json(delivered["result"])["omitted_ranges"] == [[0, len(text)]]
        assert artifacts.read_actor_source_bytes(tmp_path, "exact-width", delivered["result_source_ref"]) == text.encode()


def test_measured_frame_keeps_storage_and_reader_outcomes_that_can_reprice_a_neighbor(tmp_path, monkeypatch):
    from ouroboros.tool_result_delivery import omitted_read

    store = artifacts.store_actor_source_bytes
    rows = [_row(i, "list_files", text, meta={"tool_result_status": "ok", "tool_result_code": "OK"})
            for i, text in [("x", "1" * 2_500), ("y", "2" * 120_000)]]
    projections = {}
    for mode in ("saved", "refused", "failed"):
        writes, calls = [], []

        def track(*args, **kwargs):
            writes.append(kwargs["source_id"])
            if mode == "failed" and kwargs["source_id"] == "x":
                raise OSError("cannot save x")
            return store(*args, **kwargs)

        def readers(text, ref, omitted):
            if mode == "refused" and ref["path"].rsplit("/", 1)[-1].startswith("x-"):
                return None, None
            return omitted_read(text, ref, omitted), ref["read"]["arguments"]

        monkeypatch.setattr(artifacts, "store_actor_source_bytes", track)
        delivered, receipt = project_tool_result_batch(
            rows, [], [], drive_root=tmp_path, task_id=mode, policy="measured_frame",
            fit_candidate=measured_fit(window=28_000, reserve=4_096, calls=calls), reader_available=readers,
        )
        assert writes == ["x", "y"]
        assert len(calls) == receipt["measurements"]
        projections[mode] = [row["result"] for row in delivered]
    saved, refused, failed = (projections[mode] for mode in ("saved", "refused", "failed"))
    assert saved[0] == rows[0]["result"]  # Whole at the kept width, but its source still mattered.
    assert "read" not in _source_ref(refused[0]) and "read_omitted" not in _view_json(refused[0])
    assert FULL_SOURCE_UNAVAILABLE in failed[0]
    assert len({tuple(map(tuple, _view_json(view[1])["shown_ranges"])) for view in (saved, refused, failed)}) == 3


@pytest.mark.parametrize("name, page", [("run_command", False), ("read_file", True)])
def test_canonical_source_is_longer_than_an_unsaved_cut_even_when_no_reads_are_offered(tmp_path, name, page):
    from ouroboros.tool_result_delivery import omitted_read, persist_result_source

    text = "abcdef\n" * 500
    ref = persist_result_source(tmp_path, "size-example", "x", text)
    assert ref
    kwargs = dict(head_chars=8, tail_chars=4, tool_name=name, page=page,
                  facts={"is_error": not page, "status": "ok" if page else "error", "code": "X" * 110},
                  delivery={"limiters": ["explicit_view", "physical_pressure"], "unasked_results": 12_345})
    unsaved = render_result_view(text, **kwargs)[0]
    assert _view_json(unsaved)["delivery"]["source_status"] == "source_unavailable"
    for reader in (False, True, lambda *_: (None, None), lambda t, r, o: (omitted_read(t, r, o), None),
                   lambda _t, r, _o: (None, r["read"]["arguments"])):
        saved = render_result_view(text, source_ref=ref, reader_available=reader, **kwargs)[0]
        assert _view_json(saved)["delivery"]["source_status"] == "ready" and len(saved) > len(unsaved)


def test_even_the_minimum_request_not_fitting_is_named_and_sources_are_kept(tmp_path):
    ctx = _ctx(tmp_path)
    rows = [_row(f"r{i}", "run_command", "z" * 50_000 + f"\nEND{i}", args={"cmd": ["x"]}) for i in range(3)]
    messages, trace = _deliver(ctx, rows, measured_fit(window=600, reserve=200))
    receipt = trace["tool_result_delivery"][0]
    assert receipt["status"] == "minimum_view_unfit"
    for i, message in enumerate(messages):
        view = _view_json(message["content"])
        assert view["shown_ranges"] == [] and view["omitted_ranges"] == [[0, 50_005]]
        assert trace["tool_calls"][i]["result_source_status"] == "ready"
        ref = _source_ref(message["content"])
        assert artifacts.read_actor_source_bytes(tmp_path, ctx.task_id, ref).decode("utf-8") == rows[i]["result"]


def test_native_image_message_in_the_transcript_is_measured_not_altered(tmp_path):
    ctx = _ctx(tmp_path)
    image = {"role": "user", "content": [
        {"type": "text", "text": "look at this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 60_000}},
    ]}
    before = json.dumps(image, sort_keys=True)
    rows = [_row("i", "run_command", "x" * 100_000, args={"cmd": ["x"]})]
    messages, trace = _deliver(ctx, rows, measured_fit(window=30_000, reserve=2_000), messages=[image])
    assert json.dumps(messages[0], sort_keys=True) == before
    assert trace["tool_calls"][0]["result_partial"] is True
    assert trace["tool_result_delivery"][0]["status"] == "projected"


# --- the projection seam ----------------------------------------------------

def test_project_tool_result_batch_keeps_its_default_contract_and_rejects_unknown_policy(tmp_path):
    """The default policy is the consolidator's moved contract: the callback's own
    ``accepted`` verdict drives a prefix search (the measured policy never reads it)."""
    rows = [_row("p", "run_command", "x" * 100_000, args={"cmd": ["x"]})]
    measured = measured_fit(window=10_000, reserve=1_000)

    def fit(messages, schemas):
        facts = measured(messages, schemas)
        return {**facts, "accepted": facts["estimated_input_tokens"] + 1_000 <= 10_000}

    out, receipt = project_tool_result_batch(rows, [], [], drive_root=tmp_path, task_id="t", fit_candidate=fit)
    assert rows[0]["result"] == "x" * 100_000 and "result_partial" not in rows[0]  # inputs untouched
    assert receipt["status"] == "projected"
    assert out[0]["result_partial"] is True and "[Tool result source view]" in out[0]["result"]
    assert fit([*[], {"role": "tool", "tool_call_id": "p", "content": out[0]["result"]}], [])["accepted"] is True
    with pytest.raises(ValueError):
        project_tool_result_batch(rows, [], [], drive_root=tmp_path, task_id="t",
                                  fit_candidate=fit, policy="not_a_policy")


def test_handle_tool_calls_delivers_through_the_measured_frame(tmp_path):
    from ouroboros.tools.tool_result import LegacyTextResultAdapter
    from ouroboros.loop_tool_execution import StatefulToolExecutor

    class _Tools:
        CODE_TOOLS = set()

        def __init__(self):
            self._ctx = SimpleNamespace(task_metadata={}, drive_root=tmp_path, task_id="h")

        def get_timeout(self, _name):
            return 10

        def execute_result(self, name, args):
            return LegacyTextResultAdapter.from_text(name, "HEAD\n" + "k" * 300_000 + "\nTAIL")

    assert inspect.signature(handle_tool_calls).parameters["fit_candidate"].kind is inspect.Parameter.KEYWORD_ONLY
    tools = _Tools()
    logs = tmp_path / "logs"
    logs.mkdir()
    messages = [{"role": "user", "content": "run it"}]
    trace = {"tool_calls": []}
    calls = []
    errors = handle_tool_calls(
        [{"id": "call-1", "type": "function",
          "function": {"name": "run_command", "arguments": json.dumps({"cmd": ["x"]})}}],
        tools, logs, "h", StatefulToolExecutor(), messages, trace, lambda _t: None,
        fit_candidate=measured_fit(window=20_000, reserve=2_000, calls=calls), tool_schemas=[{"type": "function"}],
    )
    assert errors == 0 and calls and calls[-1]["estimated_input_tokens"] + 2_000 <= 20_000
    assert messages[-1]["role"] == "tool" and messages[-1]["tool_call_id"] == "call-1"
    assert "HEAD\n" in messages[-1]["content"] and "\nTAIL" in messages[-1]["content"]
    assert trace["tool_calls"][0]["result_partial"] is True
    assert trace["tool_result_delivery"][0]["round_id"] is None or isinstance(trace["tool_result_delivery"][0]["round_id"], str)


@pytest.mark.parametrize(("args", "has_byte", "has_literal"), [
    ({}, True, True),
    ({"search": "\udcff"}, True, False),
    ({"search": r"\udcff"}, False, True),
    ({"words": ["needle"]}, True, True),
    ({"words": ["needle\udcff"]}, True, True),
], ids=["unfiltered", "byte", "literal", "words", "words-delimiter"])
def test_chat_history_delivers_exact_byte_spellings_through_the_measured_frame(
    tmp_path, monkeypatch, args, has_byte, has_literal,
):
    from ouroboros import dialogue_store
    from ouroboros.loop_tool_execution import StatefulToolExecutor
    from ouroboros.tool_result_record import read_tool_result_record
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    ctx = _ctx(tmp_path)
    byte_text = "needle café \udcff (keeps C:\\notes)"
    literal_text = r"needle café \udcff (keeps C:\notes)"
    for index, text in enumerate((byte_text, literal_text)):
        dialogue_store.append(tmp_path, "chat", {
            "ts": f"2026-08-21T09:0{index}:00Z", "direction": "in", "chat_id": 1, "text": text,
        })
    tools = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=tmp_path)
    tools.set_context(ctx)
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    call = {"id": "history", "type": "function",
            "function": {"name": "chat_history", "arguments": json.dumps(args)}}
    messages = [{"role": "assistant", "content": "", "tool_calls": [call]}]
    trace, measurements = {"tool_calls": []}, []
    errors = handle_tool_calls([call], tools, logs, ctx.task_id, StatefulToolExecutor(), messages, trace,
                               lambda _text: None, fit_candidate=measured_fit(window=20_000, calls=measurements))
    assert errors == 0 and measurements and not trace["tool_calls"][0].get("result_partial")
    reply = messages[-1]
    record = read_tool_result_record(reply)
    assert record["state"] == "recorded" and record["facts"]["status"] == "ok"
    label = "[JSON literal] "
    header, body = reply["content"].split("\n\n", 1)
    total = int(has_byte) + int(has_literal)
    assert (f"total={total};" in header if "words" in args else header.startswith(f"Showing {total} of {total} "))
    lines = body.split("\n")
    decoded = [json.loads(line[len(label):]) for line in lines if line.startswith(label)]
    assert len(decoded) == int(has_byte)
    assert not decoded or decoded[0].endswith(byte_text)
    assert any(line.endswith(literal_text) for line in lines) is has_literal


def test_without_a_known_frame_no_tool_name_or_path_gets_an_invented_cap(tmp_path):
    big = "q" * 400_000
    rows = [_row(f"{tool}-{index}", tool, big, args=args)
            for tool in ("run_command", "read_file", "get_task_result", "web_fetch", "unknown_tool")
            for index, args in enumerate(({}, {"path": "docs/architecture/06-1-loop-tools-and-safety.md"}))]
    for fit in (None, measured_fit()):  # no measurement at all, and one that knows neither window nor target
        messages, trace = _deliver(_ctx(tmp_path), rows, fit)
        assert [message["content"] == big for message in messages] == [True] * len(rows)
        assert all("result_partial" not in row for row in trace["tool_calls"])
    view = render_result_view(big, head_chars=500, tail_chars=500, tool_name="run_command")[0]
    assert len(view) < 3_000 and FULL_SOURCE_UNAVAILABLE in view and "omitted 500\u2013399500" in view


# --- the readers --------------------------------------------------------------

def test_render_line_slice_max_chars_names_complete_lines_and_the_next_cursor():
    content = "aaaa\nbbbb\ncccc\ndddd\n"
    extent = {}
    out = _render_line_slice("f", content, max_lines=4, start_line=1, start_char=2, max_chars=9, extent=extent)
    # Both cursors count source characters; a partial row keeps its own line number.
    assert out == ("# f \u2014 lines 1\u20134 of 4 (from char 2 of this window, 9 chars; next start_char=11)\n"
                   "     1\taa\n     2\tbbbb\n     3\tc")
    assert extent["partial_head"] is True and extent["partial_tail"] is True
    # line_ends are display offsets of COMPLETE rows only: row 2 ends after 10 + 12 chars.
    assert extent["first_line"] == 2 and extent["end_line"] == 2 and extent["line_ends"] == (22,)
    assert extent["source_start_char"] == 2 and extent["source_end_char"] == 11 and extent["body_chars"] == 9
    # Without a budget the facts are the ones every existing consumer already reads.
    extent2 = {}
    out2 = _render_line_slice("f", content, max_lines=4, start_line=1, start_char=2, extent=extent2)
    assert out2 == ("# f \u2014 lines 1\u20134 of 4 (from char 2 of this window)\n"
                    "     1\taa\n     2\tbbbb\n     3\tcccc\n     4\tdddd\n")
    assert extent2["end_line"] == 4 and extent2["partial_tail"] is False and extent2["line_ends"] == (22, 34, 46)
    # A budget larger than the window changes nothing; zero or junk means no budget.
    numbered = "".join(f"{n:>6}\t{line}" for n, line in enumerate(content.splitlines(keepends=True), 1))
    assert _render_line_slice("f", content, max_lines=4, max_chars=10_000) == "# f \u2014 lines 1\u20134 of 4\n" + numbered
    assert _render_line_slice("f", content, max_lines=4, max_chars=0) == "# f \u2014 lines 1\u20134 of 4\n" + numbered


def test_one_giant_unicode_line_is_reconstructed_exactly_through_char_pages(tmp_path):
    ctx = _ctx(tmp_path)
    line = "".join(f"{i:05d}\u03a9\U0001f989" for i in range(30_000))  # 210,000 code points, no newline
    rows = [_row("line", "run_command", line, args={"cmd": ["x"]})]
    messages, trace = _deliver(ctx, rows, measured_fit(window=20_000, reserve=2_000))
    content = messages[0]["content"]
    view, ref = _view_json(content), _source_ref(content)
    assert view["complete_chars"] == len(line) and view["range_basis"] == RESULT_VIEW_BASIS
    (o0, o1), = view["omitted_ranges"]
    # The view's own address reads exactly the omitted range, nothing else.
    args = dict(view["read_omitted"])
    assert args.pop("tool") == "read_file"
    row = f"{1:>6}\t"  # one source line: one numbered display row
    header, body = _read_file(ctx, **args).split("\n", 1)
    assert body == row + line[o0:o1] and f"next start_char={o1}" in header
    assert ctx.last_read_view["source_start_char"] == o0 and ctx.last_read_view["source_end_char"] == o1
    # Pages of 7,000 code points reconstruct the whole line exactly; each page
    # names the cursor the next page starts from.
    pieces, cursor = [], 0
    while cursor < len(line):
        rendered = _read_file(ctx, ref["path"], root="artifact_store", start_line=1, max_lines=1,
                              start_char=cursor, max_chars=7_000)
        header, body = rendered.split("\n", 1)
        assert body.startswith(row)
        body = body[len(row):]
        assert body and body == line[cursor:cursor + len(body)]
        if cursor + len(body) < len(line):
            assert f"next start_char={cursor + len(body)}" in header
        pieces.append(body)
        cursor += len(body)
    assert "".join(pieces) == line and len(pieces) == 30
    # Reading a saved result never repeats the action: the source is a plain file read.
    assert artifacts.read_actor_source_bytes(tmp_path, ctx.task_id, ref).decode("utf-8") == line


def test_requested_result_view_classifies_declared_range_parameters():
    assert requested_result_view({"cmd": ["x"]}) is None
    assert requested_result_view(None) is None
    assert requested_result_view({"view_head_chars": 100, "view_tail_chars": 0}) == (100, 0)
    assert requested_result_view({"view_tail_chars": "500"}) == (0, 500)
    assert requested_result_view({"view_head_chars": -3}) == (0, 0)
    assert requested_result_view({"path": "a", "max_lines": 10}) == (None, None)
    assert requested_result_view({"path": "a", "end_line": 100}) == (None, None)  # read_file's accepted spelling
    assert requested_result_view({"task_id": "t", "source_start_char": 0, "source_end_char": 9}) == (None, None)
    assert requested_result_view({"task_id": "t", "offset": 2, "limit": 5}) == (None, None)
    assert requested_result_view({"run_id": 7, "page": 2}) is None
    assert requested_result_view({"cursor": "2"}) is None
    assert requested_result_view({"run_id": 7, "tail_lines": 500}) == (None, None)
    assert requested_result_view({"topic": "x", "end_char": 2000}) == (None, None)  # a first page: start omitted = 0
    assert requested_result_view({"topic": "x", "start_char": 0}) == (None, None)
    assert requested_result_view({"topic": "x", "start_char": None, "end_char": None}) is None  # null names no range
    from ouroboros.tool_capabilities import requested_call_view
    page = {"name": "mcp_slack__history", "arguments": {"channel": "c", "limit": 200}}
    assert requested_call_view("call_mcp_tool", page) == (None, None)  # the gateway's inner arguments chose a page
    assert requested_call_view("call_mcp_tool", {**page, "arguments": json.dumps(page["arguments"])}) == (None, None)
    assert requested_call_view("call_mcp_tool", {**page, "arguments": json.dumps(page["arguments"])[:-1]}) is None  # refused
    assert requested_call_view("call_mcp_tool", {"name": "mcp_slack__history", "arguments": {"channel": "c"}}) is None
    assert requested_call_view("enable_tools", {"tools": "mcp_gmail"}) == (None, None)  # a catalog view the mind asked for
    assert requested_call_view("read_file", {"path": "a"}) is None
    assert requested_call_view("knowledge_read", {"topic": "x", "end_char": 2000}) == (None, None)


def test_a_namespace_listing_is_a_chosen_view_and_an_unscoped_listing_is_not(tmp_path):
    """The connections map sends an integrating focus to list_available_tools(namespace=...) for complete MCP
    descriptions: that listing reaches the model whole when it fits the window, though larger than the unasked share;
    the same text from an unscoped call keeps the bounded head and tail."""
    from ouroboros.tool_capabilities import requested_call_view

    text = "- 'tool' → mcp_docs__tool [not loaded]: " + "Read one page. " * 4_000 + "WARNING: never on prod.\n" + "z" * 60_000
    delivered = {}
    for case, args in (("scoped", {"namespace": "mcp_docs"}), ("unscoped", {})):
        rows = [_row(case, "list_available_tools", text, args=args)]
        messages, trace = _deliver(_ctx(tmp_path, f"listing-{case}"), rows, measured_fit(window=60_000, reserve=2_000))
        delivered[case] = (messages[0]["content"], trace)
    assert len(text) // 4 > 60_000 // 8  # past the unasked eighth, inside the window
    assert delivered["scoped"][0] == text and not delivered["scoped"][1]["tool_calls"][0].get("result_partial")
    assert "WARNING: never on prod." not in delivered["unscoped"][0]
    assert delivered["unscoped"][1]["tool_calls"][0]["result_source_view"]["requested"] is False
    assert requested_call_view("list_available_tools", {"namespace": "mcp_docs", "view_head_chars": 10}) == (10, 0)
    assert requested_call_view("list_available_tools", {"namespace": "builtin"}) == (None, None)  # any named namespace
    assert requested_call_view("list_available_tools", {"namespace": " "}) is None


def test_a_gateway_page_and_a_catalog_view_stay_protected_from_the_passes():
    """Size passes spare chosen reads: a page chosen inside call_mcp_tool's arguments and the schema text enable_tools
    showed are chosen; an unasked MCP result through the same gateway is not."""
    from ouroboros import context_compaction
    from ouroboros.context_source_view import chosen_read_units

    calls = (("page", "call_mcp_tool", {"name": "mcp_slack__history", "arguments": {"channel": "c", "limit": 200}}),
             ("catalog", "enable_tools", {"tools": "mcp_slack"}),
             ("plain", "call_mcp_tool", {"name": "mcp_slack__history", "arguments": {"channel": "c"}}))
    messages = [{"role": "user", "content": "go"}]
    for call_id, name, args in calls:
        messages += [{"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {
            "name": name, "arguments": json.dumps(args)}}]}, {"role": "tool", "tool_call_id": call_id, "content": "x" * 400}]
    units = context_compaction.context_units(messages, scope="tool")
    protected = {messages[unit.start]["tool_calls"][0]["id"] for unit in units if unit.unit_id in chosen_read_units(messages, units)}
    assert protected == {"page", "catalog"}


@pytest.mark.parametrize("args,explicit", [
    ({"method": "list", "kind": "artifact", "target": 7, "cursor": "2"}, False),
    ({"method": "list", "kind": "artifact", "target": 7, "page": 2}, False),
    ({"method": "get", "kind": "run", "target": 7, "include": ["log"], "tail_lines": 500}, True),
])
def test_github_line_windows_but_not_navigation_tokens_choose_result_form(tmp_path, args, explicit):
    tool = "github_read"
    # The produced view exceeds the unsolicited share but fits the physical frame.
    # An otherwise identical unrequested result remains subject to that share.
    text = "chosen result\n" + "x" * 120_000 + "\nEND"
    asked, asked_trace = _deliver(_ctx(tmp_path, "asked"),
        [_row("asked", tool, text, args=args)], measured_fit(window=60_000, reserve=2_000))
    plain, plain_trace = _deliver(_ctx(tmp_path, "plain"),
        [_row("plain", tool, text, args={"run_id": 7})], measured_fit(window=60_000, reserve=2_000))
    assert (asked[0]["content"] == text) is explicit
    assert bool(asked_trace["tool_calls"][0].get("result_partial")) is not explicit
    assert plain_trace["tool_calls"][0]["result_partial"] is True
    assert plain[0]["content"] != text
    ref = _source_ref(plain[0]["content"])
    assert artifacts.read_actor_source_bytes(tmp_path, "plain", ref).decode() == text


def test_producer_page_sizes_stay_positive_ints_for_every_paging_consumer():
    for name in list(TOOL_RESULT_LIMITS) + ["unknown_tool", "", "get_task_result"]:
        limit = tool_result_limit(name)
        assert type(limit) is int and limit > 0, name
    assert tool_result_limit("unknown_tool") == DEFAULT_TOOL_RESULT_LIMIT
    for module in ("ouroboros.tools.github_checks", "ouroboros.tools.chronicle",
                   "ouroboros.tools.delegate_terminal_evidence", "ouroboros.skill_publish_result",
                   "ouroboros.tools.delegate", "ouroboros.tools.followup",
                   "ouroboros.skill_catalogue", "ouroboros.delegate_supervision",
                   "ouroboros.delegate_interactions", "ouroboros.tools.recent_tasks"):
        source = inspect.getsource(importlib.import_module(module))
        assert "tool_result_limit(" in source, module


@pytest.mark.parametrize("body_chars,cut", [(20_000, False), (100_000, True)])
def test_chosen_body_survives_a_full_host_prefix_unless_it_alone_exceeds_usable_input(tmp_path, body_chars, cut):
    ctx = _ctx(tmp_path)
    text = "r" * body_chars
    fit = measured_fit(window=20_000, reserve=2_000)
    messages, trace = _deliver(ctx, [_row("chosen", "read_file", text, args={"max_lines": 2000})], fit,
        messages=[{"role": "system", "content": "host material " * 10_000}])
    delivered = next(m for m in messages if m.get("tool_call_id") == "chosen")
    assert (delivered["content"] != text) == cut
    receipt = trace["tool_result_delivery"][0]
    assert receipt["recovery_required"] is True
    if cut:
        assert trace["tool_calls"][0]["result_source_view"]["cut_reason"] == "chosen_body_exceeds_usable_input"
    else:
        assert not trace["tool_calls"][0].get("result_partial")


@pytest.mark.parametrize(("tool", "reader"), [
    ('chat_history', False),
    ('journal_read', True),
    ('tree_read', True),
    ('recent_tasks', False),
    ('query_code', True),
    ('query_data', False),
    ('knowledge_read', False),  # Presence loads knowledge_read without read_file: its own ranges page a cut read
    ('run_shell', True),
])
def test_range_recovery_respects_pageable_tool_and_loaded_reader(tool, reader):
    from ouroboros.tool_result_delivery import render_result_view
    text, view = render_result_view('complete source ' * 2000, head_chars=30, tail_chars=30,
        tool_name=tool, source_ref={'path': 'exact/result.txt', 'read': {'tool': 'read_file'}}, reader_available=reader)
    assert view and 'exact/result.txt' in text
    if tool != 'run_shell':
        assert "this tool's declared parameters" in text
        assert 'Do not rerun' not in text
    else:
        assert 'Do not rerun' in text
    assert ('Read the exact source above' in text) is reader
    assert ('read_omitted' in view) is reader


# --- a file page in the measured frame ----------------------------------------

def _scene(lines: int = 471, marker: int = 243) -> str:
    """The saved 9B scene's shape: one supplier code in the middle of an ordinary long file."""
    ordinary = "    value_{0:03d} = compute({0}, scale=SCALE)  # ordinary line\n"
    return "".join("    raise PartError('B-214')  # the supplier code the answer needs\n" if n == marker
                   else ordinary.format(n) for n in range(1, lines + 1))


def _page(cid, content, *, where=None, tool="read_file", args=None, typed=True, view=True, status="ok",
          opened="active_workspace", target=None):
    """A file read as its reader returns it: the rendered text and, when ``typed``, the producer's typed result,
    whose ``read_view`` names a real file under ``where`` (the test's own folder), or ``target``, opened through
    the ``opened`` root, as ``_stamp_read_view`` does."""
    extent = {}
    text = _render_line_slice("active_workspace:scene.py", content, extent=extent)
    keys = ("body_start", "body_chars", "source_start_char", "source_end_char", "complete_chars", "complete_sha256",
            "range_basis", "source_masked", "display_map")
    read_view = {"opened_root": opened, **{key: extent[key] for key in keys if key in extent}}
    if where is not None or target is not None:
        target = target or where / "repo" / "scene.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        read_view["target"] = str(target)
    result = ToolResult(status=status, code="OK" if status == "ok" else "TOOL_REPORTED_FAILURE", text=text,
                        meta={"read_view": read_view} if view else {})
    return text, _row(cid, tool, text, args=args or {"path": "scene.py"}, is_error=status != "ok",
                      **({"typed": result} if typed else {}))


def _page_ctx(tmp_path, task_id, owner=None):
    ctx = _ctx(tmp_path, task_id)
    if owner:
        ctx._pending_owner_dialogue = [dict(owner)]
    return ctx


def _window_for(tmp_path, make_rows, reserve, room, owner=None):
    """The measured whole batch on the same transcript (no bound: the frame only measures), plus reserve and room."""
    probe = []
    _deliver(_page_ctx(tmp_path, "near-p", owner), make_rows(), measured_fit(reserve=reserve, calls=probe))
    return probe[0]["estimated_input_tokens"] + reserve + room


@pytest.mark.parametrize("room,whole", [(1, True), (0, True), (-1, False)])
def test_an_unasked_file_page_is_whole_whenever_the_window_holds_it(tmp_path, room, whole):
    """The 9B case: a plain read of a 471-line file, past the unasked eighth but inside the window beside the
    owner's late words (and the rows the next send adds, none here), arrives whole with its middle line and saves
    no copy. One token short, only the window cuts it, and its first line says so above the producer's header."""
    owner = {"role": "user", "content": "Which supplier code does the parser raise?"}
    content, reserve = _scene(), 2_000
    text = _page("page", content)[0]
    window = _window_for(tmp_path, lambda: [_page("page", content, where=tmp_path)[1]], reserve, room, owner)
    assert math.ceil(window / RECLAIM_LOW_WATER_DIVISOR) < len(text) // 4  # past the unasked eighth
    calls = []
    messages, trace = _deliver(_page_ctx(tmp_path, "near-r", owner), [_page("page", content, where=tmp_path)[1]],
                               measured_fit(window=window, reserve=reserve, calls=calls, tail=0))
    delivered = next(m["content"] for m in messages if m.get("tool_call_id") == "page")
    assert owner in messages
    assert measured_fit(window=window, reserve=reserve)(messages, [])["estimated_input_tokens"] + reserve <= window
    if whole:
        assert delivered == text and "B-214" in delivered
        assert "tool_result_delivery" not in trace and "result_partial" not in trace["tool_calls"][0]
        assert not _source_dir(tmp_path, "near-r").exists()
        return
    receipt = trace["tool_result_delivery"][0]
    assert receipt["status"] == "projected" and receipt["recovery_required"] is False
    assert len(calls) == receipt["measurements"]  # the delivered request was measured independently above
    first, second = delivered.split("\n", 2)[:2]
    assert first.startswith(PAGE_CUT_NOTICE) and second.startswith("# active_workspace:scene.py")
    source_view = trace["tool_calls"][0]["result_source_view"]
    assert source_view["delivery"]["limiters"] == ["physical_pressure"]  # the window, not the unasked share
    assert source_view["delivery"]["selection"] == "automatic" and source_view["requested"] is False
    assert "cut_reason" not in source_view and _shown_chars(source_view) > len(text) // 2


@pytest.mark.parametrize("saved", [True, False], ids=["saved", "unsaved"])
def test_a_page_the_window_cuts_says_so_and_its_omitted_part_reads_back(tmp_path, monkeypatch, saved):
    """Past the window the page keeps a head and a tail at exact positions of its saved copy, its first line says
    so, and the omitted part (here the needed line) is one exact read away; without a copy, the line says that."""
    content, reserve = _scene(), 2_000
    text = _page("page", content)[0]
    window = _window_for(tmp_path, lambda: [_page("page", content, where=tmp_path)[1]], reserve, -(len(text) // 16))
    if not saved:
        def _boom(*_a, **_k):
            raise OSError("disk full")
        monkeypatch.setattr(artifacts, "store_actor_source_bytes", _boom)
    ctx = _page_ctx(tmp_path, "near-r")
    messages, trace = _deliver(ctx, [_page("page", content, where=tmp_path)[1]],
                               measured_fit(window=window, reserve=reserve, tail=0))
    delivered = messages[0]["content"]
    view = _view_json(delivered)
    (h0, h1), (t0, t1) = view["shown_ranges"]
    assert h0 == 0 and view["omitted_ranges"] == [[h1, t0]] and t1 == view["complete_chars"] == len(text)
    assert _shown_chars(view) > len(text) // 2 and "B-214" not in delivered and text[t0:] in delivered
    assert trace["tool_result_delivery"][0]["status"] == "projected"
    if not saved:
        assert delivered.startswith(PAGE_CUT_UNSAVED + "\n" + text[:h1]) and PAGE_CUT_NOTICE not in delivered
        assert FULL_SOURCE_UNAVAILABLE in delivered and "read_omitted" not in view
        assert trace["tool_calls"][0]["result_source_status"] == "source_unavailable"
        return
    assert delivered.startswith(PAGE_CUT_NOTICE + "; read_omitted in RESULT_VIEW_JSON reads the omitted part.]\n"
                                + text[:h1])
    assert artifacts.read_actor_source_bytes(tmp_path, ctx.task_id, _source_ref(delivered)).decode("utf-8") == text
    args = dict(view["read_omitted"])
    assert args.pop("tool") == "read_file" and "B-214" in _read_file(ctx, **args)
    assert ctx.last_read_view["source_start_char"] == h1 and ctx.last_read_view["source_end_char"] == t0


@pytest.mark.parametrize("tool,args,typed,view,status", [
    ("read_file", None, True, True, "ok"),
    ("gateway", None, True, True, "ok"),
    ("call_tool", {"name": "read_file", "arguments": {"path": "scene.py"}}, True, False, "ok"),
    ("read_file", None, False, True, "ok"),
    ("read_file", None, True, True, "error"),
    ("run_command", {"cmd": ["cat", "scene.py"]}, False, True, "ok"),
], ids=["read", "gateway", "unresolved-gateway", "untyped-read", "failed-read", "command"])
def test_only_a_typed_successful_page_takes_room_past_the_unasked_share(tmp_path, tool, args, typed, view, status):
    """The producer's typed read_view decides. An admitted call_tool read runs as read_file itself: its row is
    built from the executor's own resolution, and the reader's typed result rides it. The same text without that
    view (an untyped or failed read, a gateway envelope that stayed its own, a command printing the file) keeps the
    unasked share and no page line."""
    content = _scene()
    if tool == "gateway":
        from ouroboros.tools.tool_discovery import resolve_gateway_call

        call = resolve_gateway_call({"id": "page", "type": "function", "function": {
            "name": "call_tool", "arguments": json.dumps({"name": "read_file", "arguments": {"path": "scene.py"}})}})
        assert call["via"] == "call_tool"
        tool, args = call["function"]["name"], json.loads(call["function"]["arguments"])
        assert tool == "read_file"

    def rows():
        return [_page("page", content, where=tmp_path, tool=tool, args=args, typed=typed, view=view,
                      status=status)[1]]

    text = rows()[0]["result"]
    window = _window_for(tmp_path, rows, 2_000, 100)
    messages, trace = _deliver(_page_ctx(tmp_path, "near-r"), rows(),
                               measured_fit(window=window, reserve=2_000, tail=0))
    delivered = messages[0]["content"]
    if typed and view and status == "ok":
        assert delivered == text and "tool_result_delivery" not in trace
        return
    assert delivered != text and not delivered.startswith("[Partial view")
    assert trace["tool_calls"][0]["result_source_view"]["delivery"]["limiters"] == ["unsolicited_share"]


def test_pages_share_what_the_window_leaves_and_other_output_keeps_its_share(tmp_path):
    """Two pages, a large log and a tiny result in a window that cannot hold them: the tiny result stays whole, the
    log keeps the share it has beside untyped reads (their page lines aside), and typed pages split the rest
    equally, each saying it is cut."""
    content, shown = _scene(), {}
    for typed in (True, False):
        rows = [_page(cid, content, where=tmp_path, typed=typed)[1] for cid in ("p1", "p2")] + [
            _row("log", "run_command", "x" * 400_000, args={"cmd": ["x"]}),
            _row("tiny", "run_command", "ok", args={"cmd": ["y"]})]
        calls = []
        messages, trace = _deliver(_page_ctx(tmp_path, "pair-t" if typed else "pair-u"), rows,
                                   measured_fit(window=14_000, reserve=1_000, calls=calls, tail=0))
        receipt = trace["tool_result_delivery"][0]
        assert receipt["status"] == "projected" and len(calls) == receipt["measurements"]
        assert measured_fit(window=14_000, reserve=1_000)(messages, [])["estimated_input_tokens"] + 1_000 <= 14_000
        by_id = {m.get("tool_call_id"): m["content"] for m in messages}
        assert by_id["tiny"] == "ok" and all(by_id[cid].startswith(PAGE_CUT_NOTICE) is typed for cid in ("p1", "p2"))
        shown[typed] = {cid: _shown_chars(_view_json(by_id[cid])) for cid in ("p1", "p2", "log")}
    assert abs(shown[True]["p1"] - shown[True]["p2"]) <= 2
    assert shown[True]["p1"] > 4 * shown[False]["p1"]  # the window, past the share they keep as untyped reads
    assert shown[True]["log"] >= shown[False]["log"] * 0.97  # other output is not displaced


@pytest.mark.parametrize("ordinary", ["a", "\\"], ids=["flat", "escaped"])
def test_a_page_beside_dense_output_is_priced_as_sent_not_at_the_batch_rate(tmp_path, ordinary):
    """A page beside a large log whose characters cost more on the wire (escaped backslashes): the window holds the
    whole page next to the log's delivered view, so the page arrives whole and saves no copy; the log keeps its own
    unasked share. (Priced at the batch's mixed rate, the escaped case cut the page to 24,911 of 31,035 chars.)"""
    text, page = _page("page", _scene(), where=tmp_path)
    calls = []
    messages, trace = _deliver(_page_ctx(tmp_path, f"mixed-{ord(ordinary)}"),
                               [page, _row("log", "run_command", ordinary * 400_000, args={"cmd": ["x"]})],
                               measured_fit(window=14_000, reserve=1_000, calls=calls, tail=0))
    by_id = {m.get("tool_call_id"): m["content"] for m in messages}
    assert by_id["page"] == text and "B-214" in by_id["page"]
    assert measured_fit(window=14_000, reserve=1_000)(messages, [])["estimated_input_tokens"] + 1_000 <= 14_000
    receipt = trace["tool_result_delivery"][0]
    assert receipt["status"] == "projected" and len(calls) == receipt["measurements"]
    rows_by_id = {row["tool_call_id"]: row for row in trace["tool_calls"]}
    assert "result_partial" not in rows_by_id["page"] and [p["tool_call_id"] for p in receipt["partial"]] == ["log"]
    assert "unsolicited_share" in rows_by_id["log"]["result_source_view"]["delivery"]["limiters"]
    saved = [path.read_bytes() for path in _source_dir(tmp_path, f"mixed-{ord(ordinary)}").rglob("*") if path.is_file()]
    assert saved and text.encode("utf-8") not in saved  # the log's copy only


def test_chosen_page_forms_stay_exact_beside_an_unasked_page_that_grows(tmp_path):
    """Explicit and zero views of a typed page keep their exact chosen ranges, with the page line; the unasked page
    beside them takes the room they leave, whole here."""
    content = _scene()
    rows = [_page(cid, content, where=tmp_path, args=args)[1] for cid, args in (
        ("asked", {"path": "scene.py", "view_head_chars": 600, "view_tail_chars": 200}),
        ("zero", {"path": "scene.py", "view_head_chars": 0, "view_tail_chars": 0}), ("plain", None))]
    text = rows[2]["result"]
    messages, trace = _deliver(_page_ctx(tmp_path, "forms"), rows, measured_fit(window=14_000, reserve=1_000, tail=0))
    assert trace["tool_result_delivery"][0]["status"] == "projected"
    by_id = {m.get("tool_call_id"): m["content"] for m in messages}
    assert by_id["plain"] == text and "B-214" in by_id["plain"]
    asked, zero = _view_json(by_id["asked"]), _view_json(by_id["zero"])
    assert asked["shown_ranges"] == [[0, 600], [len(text) - 200, len(text)]] and zero["shown_ranges"] == []
    assert by_id["asked"].startswith(PAGE_CUT_NOTICE) and by_id["zero"].startswith(PAGE_CUT_NOTICE)
    rows_by_id = {row["tool_call_id"]: row for row in trace["tool_calls"]}
    assert rows_by_id["asked"]["result_source_view"]["requested"] is True
    assert "explicit_view" in rows_by_id["zero"]["result_source_view"]["delivery"]["limiters"]


def test_low_keeps_other_output_in_its_share_while_a_page_takes_the_window(tmp_path):
    """Low's input-only target never blinds the page: it arrives whole from the window, with no saved copy, while
    the log beside it keeps the eighth. With only a target (no known window) the page keeps the old share."""
    content = _scene()

    def rows():
        return [_page("page", content, where=tmp_path)[1],
                _row("log", "run_command", "x" * 60_000, args={"cmd": ["x"]})]

    text = rows()[0]["result"]
    window = measured_fit(window=40_000, reserve=2_000, tail=0)

    def low(messages, schemas):
        return {**window(messages, schemas), "target_input_tokens": 30_000}

    messages, trace = _deliver(_page_ctx(tmp_path, "low-k"), rows(), low)
    receipt = trace["tool_result_delivery"][0]
    assert receipt["status"] == "projected" and messages[0]["content"] == text
    allowance = receipt["unsolicited_allowance_tokens"]
    assert receipt["page_growth_tokens"] > 0 and allowance >= receipt["unsolicited_body_tokens"] > 0
    assert "unsolicited_share" in trace["tool_calls"][1]["result_source_view"]["delivery"]["limiters"]
    saved = [path.read_bytes() for path in _source_dir(tmp_path, "low-k").rglob("*") if path.is_file()]
    assert saved and text.encode("utf-8") not in saved  # the log's copy, none of the whole page
    messages, trace = _deliver(_page_ctx(tmp_path, "low-u"), rows(), measured_fit(target=8_000, reserve=1_000))
    receipt = trace["tool_result_delivery"][0]
    assert receipt["status"] == "capacity_unknown" and receipt["requested_room_tokens"] is None
    assert messages[0]["content"].startswith(PAGE_CUT_NOTICE)
    assert "physical_pressure" not in trace["tool_calls"][0]["result_source_view"]["delivery"]["limiters"]


@pytest.mark.parametrize("saved_tail", [37, None, 4_000], ids=["fits", "unknown", "too-large"])
def test_a_cut_page_can_only_grow_at_the_price_of_its_actual_reader(tmp_path, saved_tail):
    """Price the retained view after a binding rules out both reads. A changed quote can undo only the growth."""
    from ouroboros.context_fit import estimate_context_prompt_tokens

    text, row = _page("page", _scene(), where=tmp_path)
    priced = []

    def fit(messages, schemas):
        raw = int(estimate_context_prompt_tokens(messages, schemas))
        rendered = messages[-1]["content"]

        def price(pending=0):
            priced.append(rendered)
            tokens = saved_tail if "no read of this copy" in rendered else 100
            return None if tokens is None else (tokens, 1.0)

        return dict(estimated_input_tokens=raw, raw_input_tokens=raw, response_reserve_tokens=1_000,
                    capacity_total_tokens=7_000, measurement_density=1.0, send_tail=price)

    rows, receipt = project_tool_result_batch([row], [], [], drive_root=tmp_path, task_id="read",
        fit_candidate=fit, policy="measured_frame", reader_available=lambda *_: (None, None))
    shown = rows[0]["result"]
    view = rows[0]["result_source_view"]
    assert "read_omitted" not in view and "no read of this copy" in shown
    assert len(shown) < len(text) and rows[0]["result_source_status"] == "ready"
    assert any("no read of this copy" in value for value in priced)
    assert receipt["fit"]["estimated_input_tokens"] == fit([{"role": "tool", "tool_call_id": "page",
                                                          "content": shown}], [])["estimated_input_tokens"]
    if saved_tail == 37:
        assert receipt["send_tail_tokens"] == 37 and receipt["page_growth_tokens"] > 0
        assert receipt["fit"]["estimated_input_tokens"] + 1_000 + saved_tail <= 7_000
    else:
        assert "page_growth_tokens" not in receipt
        assert "unsolicited_share" in view["delivery"]["limiters"]
        assert len(shown) < max(map(len, priced))


@pytest.mark.parametrize(
    "view,room,density,anchored,prior",
    [
        (True, 0, 1, False, 0), (True, 1_000, 1, False, 0),
        (False, 0, 1, False, 0), (True, 0, 1.5, False, 0),
        (True, 0, 2, True, 0),
        (False, 0, 1, False, 240_000), (False, -500, 1, False, 240_000),
    ],
    ids=["edge", "room", "untyped", "dense-edge", "anchored-edge", "output-edge", "output-cut"],
)
def test_mains_next_send_fits_beside_what_a_batch_shows(
        tmp_path, monkeypatch, view, room, density, anchored, prior):
    """Main's own wiring (``loop._dispatch_tool_batch``): a page grown to the window's edge, and any other unasked
    output the window itself bounds (``prior``: earlier words leave it less than its share), leaves room for the rows
    Main's next send adds (its seal, facts row and clock line), priced by their one producer. At the edge the body
    keeps most of itself with its address; with room a page stays whole; output its share bounds far from the window
    asks for no price. In each case the next send is admitted as it goes."""
    from dataclasses import replace

    from ouroboros import loop, loop_round_limits, task_pacing
    from ouroboros.context_fit import _physical_context_for_fit, bounded_prompt_tokens_for_payload
    from ouroboros.llm_attempt import AttemptRequest, main_context_fit_refusal
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.loop_messages import append_context_facts
    from ouroboros.loop_round_limits import _RoundLimitContext
    from ouroboros.loop_tool_execution import StatefulToolExecutor
    from ouroboros.send_clock import pending_clock_row_tokens
    from ouroboros import capability_evidence
    from ouroboros.context_anchor import InputAnchor, record_input_anchor
    from ouroboros.send_clock import MainSendClock, SendClockPolicy, stamp_clock_note
    from tests._context_fit_fixtures import _plan, _projection

    reads = {"wallet": 0, "tree": 0}
    headroom = 41.0

    def wallet():
        reads["wallet"] += 1
        return {"status": "known", "remaining_usd": headroom, "limit_usd": 50.0}

    def tree(**_kwargs):
        reads["tree"] += 1
        return {"settled_usd": 2.0, "accounted_usd": 2.0, "root_limit_usd": 50.0}

    monkeypatch.setattr(task_pacing, "shared_wallet_observation", wallet)
    monkeypatch.setattr(loop, "_loop_tree_accounting", tree)
    probes, measure_trial = [], loop_round_limits._measure_trial_candidate
    markers = []

    def observe(*args, **kwargs):
        trial = measure_trial(*args, **kwargs)
        probes.append(trial.measurement)
        markers.append(getattr(args[0], "_pending_trace_calls", None))
        return trial

    monkeypatch.setattr(loop_round_limits, "_measure_trial_candidate", observe)
    # Set a route density even for the anchored case: that price would miss the preparation offset.
    if density != 1:
        monkeypatch.setattr("ouroboros.context_measurement.start_density", lambda *a, **k: (density, "fresh_route_usage"))
    text, row = _page("page", _scene(), where=tmp_path, view=view)
    call = {"id": "page", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "scene.py"}'}}

    def plan(window):
        return replace(_plan(preferred="nano", window=window), nano_projection=_projection("nano"),
                       output_reserve_tokens=1_000)

    messages = [*plan(80_000).messages_for("nano"),
                {"role": "user", "content": "x" * prior + "Which supplier code is raised?"},
                {"role": "assistant", "content": None, "tool_calls": [call]}]
    shown = {"role": "tool", "tool_call_id": "page", "content": text}
    wide = plan(80_000)
    usage, anchor = {"execution_id": "e"}, None
    clock = pending_clock_row_tokens({}, task_type="task")
    if anchored:
        monkeypatch.setattr(capability_evidence, "canonical_evidence_root", lambda: tmp_path)
        prior = loop._measure_main_context_view(
            wide, messages[:-1], [], "nano", "high", "e:round:1", usage=usage)
        transcript = prior["raw_input_tokens"]
        # A synthetic accepted wire had preparation overhead beyond the clock.
        # A density-only estimate must not accidentally match the anchor price.
        prepared = transcript + clock + 37
        accepted = 2 * prepared
        usage.update(_context_raw_input_tokens=transcript,
                     _last_round_cache_usage={"round": 1, "provider": wide.provider, "model": wide.model,
                                              "prompt_tokens": accepted})
        record_input_anchor(usage, wide, round_idx=1, estimate_tokens=prepared)
        anchor = InputAnchor(accepted, prepared, round=1, transcript_tokens=transcript)

    whole = loop._measure_main_context_view(
        wide, [*messages, shown], [], "nano", "high", "e:round:1", usage=usage)
    frame = plan(whole["estimated_input_tokens"] + whole["response_reserve_tokens"] + room)
    trace, slot, logs = {"tool_calls": []}, _ctx(tmp_path, "t"), tmp_path / "logs"
    logs.mkdir()
    slot.context_fit_plan, slot.active_context_mode, slot.active_effort = frame, "nano", "high"
    slot._accumulated_usage, slot._execution_trace, slot.messages = usage, trace, messages
    tools = SimpleNamespace(CODE_TOOLS=set(), _ctx=slot, get_timeout=lambda _name: 10,
                            execute_result=lambda _name, _args: row["tool_result"])
    limit = _RoundLimitContext(messages, SimpleNamespace(), frame.model, "high", 1, logs, "t", 1, None, usage, "task",
                               False, None, drive_root=tmp_path, tools=tools, llm_trace=trace, tool_schemas=[],
                               emit_progress=lambda *_a, **_k: None)
    if density != 1:
        quoted = loop._next_send_tail(limit, [*messages, shown], whole["estimated_input_tokens"])
        assert quoted is not None and probes, "Main did not price the trial send"
        added, rate = quoted
        trial = probes.pop()
        assert rate == trial.measurement_density
        if anchored:
            assert trial.reprojection_anchor == anchor
            expected = accepted + 2 * (trial.raw_input_tokens - transcript)
            assert trial.estimated_input_tokens == expected == whole["estimated_input_tokens"] + added
            assert expected != 2 * (trial.raw_input_tokens + clock)
        else:
            assert whole["estimated_input_tokens"] + added == math.ceil(
                (trial.raw_input_tokens + clock) * density)
    previous = {"round": 1, "wallet": {"status": "no_global_limit"}, "tree": None}
    usage["_round_money_observation"] = previous
    before_batch = dict(reads)
    markers.clear()
    slot.task_contract = {"answer_protocol": "final_answer_line"}
    loop._latch_final_answer_marker(trace, "FINAL ANSWER: 42")
    loop._dispatch_tool_batch(limit, tools, [call], StatefulToolExecutor(), None)
    assert markers == [1] * len(probes)
    assert usage["_round_money_observation"] is previous
    assert reads == {key: count + int(view or bool(prior)) for key, count in before_batch.items()}
    after_batch, headroom = dict(reads), 38.0
    priced, delivered = len(probes), next(m["content"] for m in messages if m.get("tool_call_id") == "page")
    nxt = loop._RoundModelCallContext(  # the next round's own send, measured and admitted as it goes
        llm=SimpleNamespace(), messages=list(messages), tools=tools, context_fit_plan=frame, active_model=frame.model,
        tool_schemas=[], active_effort="high", max_retries=1, drive_logs=logs, task_id="t", round_idx=2,
        event_queue=None, accumulated_usage=dict(usage), task_type="task", active_use_local=False,
        active_context_mode="nano", drive_root=tmp_path)
    loop.seal_task_transcript(nxt.messages)
    assert append_context_facts(nxt)
    assert "1 later tool calls" in nxt.messages[-1]["content"]
    assert reads == {key: count + 1 for key, count in after_batch.items()}
    observed = nxt.accumulated_usage["_round_money_observation"]
    assert observed["round"] == 2 and observed["wallet"]["remaining_usd"] == headroom
    fit = loop._measure_round_main_fit(nxt, automatic_pass_used=False)
    physical = _physical_context_for_fit(fit, frame)
    assert physical.capacity_total_tokens is not None
    payload = {"messages": project_wire_messages(nxt.messages), "tools": []}
    if anchored:
        m = fit.measurement
        assert m.reprojection_anchor == anchor and physical.measurement_density == 2
        assert m.estimated_input_tokens == accepted + 2 * (m.raw_input_tokens - transcript)
        assert probes and all(p.reprojection_anchor == anchor for p in probes)
        with MainSendClock(SendClockPolicy()).bound():
            payload = stamp_clock_note(payload, fresh_source=True)
        size = bounded_prompt_tokens_for_payload(payload, 0)
    else:
        size = bounded_prompt_tokens_for_payload(payload, 0) + clock

    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    request = AttemptRequest(
        model=nxt.active_model, provider="test", prompt_tokens_estimate=size,
        prompt_tokens_bounded_estimate=size, max_completion_tokens=1_000,
        candidate_measurement_kind="canonical_json_v1", candidate_raw_size_bytes=len(raw),
        candidate_context_size_bytes=len(raw), candidate_context_sha256=digest,
        candidate_raw_sha256=digest, physical_context=physical)
    assert main_context_fit_refusal(request) is None
    if anchored:
        # The very same candidate must be refused when its admitted room falls below its count.
        ceiling = replace(physical, capacity_total_tokens=2 * size + 999, window_record=None)
        assert main_context_fit_refusal(replace(request, physical_context=ceiling)) is not None
    if not view and not prior:  # the share leaves the window room to spare: no price is asked
        assert priced == 0 and delivered != text and not delivered.startswith("[Partial view")
        assert "unsolicited_share" in trace["tool_calls"][0]["result_source_view"]["delivery"]["limiters"]
    elif room > 0:  # the page and the next send's rows both fit: whole, without a copy, at one price
        assert priced == 1 and delivered == text and "B-214" in delivered and "tool_result_delivery" not in trace
    else:  # the body gives back the room those rows need and keeps most of itself, with its address
        receipt = trace["tool_result_delivery"][0]
        assert priced >= 2 and receipt["status"] == "projected" and receipt["recovery_required"] is False
        assert delivered.startswith(PAGE_CUT_NOTICE) is view
        assert _shown_chars(_view_json(delivered)) > len(text) * 3 // 4
        assert trace["tool_calls"][0]["result_source_view"]["delivery"]["limiters"] == ["physical_pressure"]


@pytest.mark.parametrize("case", ["log", "several", "escaped", "beside-chosen", "host-store-page", "inline-answer",
                                  "low", "nano"])
def test_an_unasked_body_leaves_the_next_sends_rows_their_room(tmp_path, case):
    """Output longer than the window's room was cut to leave about four tokens of it, so the very request that carried
    it was refused over its own facts and clock rows and memory paid for them. Every unasked body gives that room back
    and no more, also in a batch that keeps its original share and envelopes (a host-store read, an inline delegated
    answer). A chosen form and a result nothing can shorten stay as they are without the price."""
    window, reserve, tail = 80_000, 2_000, 320
    answer = {"status": "terminal", "output_delivery": {"complete": True}, "primary_output": "word " * 40_000}

    def rows():
        log = [_row("log", "run_command", "a line of the log\n" * 12_000, args={"cmd": ["x"]})]
        return {"several": [*log, _row("more", "run_command", "more\n" * 30_000, args={"cmd": ["y"]}),
                            _row("tiny", "run_command", "ok", args={"cmd": ["z"]})],
                "escaped": [_row("log", "run_command", '\t"\\' * 40_000, args={"cmd": ["x"]})],
                "beside-chosen": [_row("chosen", "read_file", "chosen line\n" * 1_000, args={"path": "m.py", "max_lines": 1_000}),
                                  *log],
                "host-store-page": [_page("log", _scene(lines=4_000), where=tmp_path, opened="task_drive")[1]],
                "inline-answer": [_row("log", "delegate_wait", json.dumps(answer), args={"run_id": "r"})],
                }.get(case, log)

    def run(name, price):
        fit = measured_fit(window=window, reserve=reserve, tail=price, target=85_000 if case == "nano" else None)
        frame = fit if case != "low" else lambda messages, schemas: {**fit(messages, schemas), "target_input_tokens": 60_000}
        messages, trace = _deliver(_page_ctx(tmp_path, f"{case}-{name}"), rows(), frame,
                                   [{"role": "user", "content": "x" * 280_000}])
        left = window - reserve - fit(messages, [])["estimated_input_tokens"]
        return left, {m["tool_call_id"]: m["content"] for m in messages[1:]}, trace["tool_result_delivery"][0]

    left, filled, _receipt = run("unpriced", None)
    assert 0 <= left < tail  # what a caller that prices no next send still gets
    left, shown, receipt = run("priced", tail)
    assert tail <= left < 2 * tail
    assert receipt["status"] == "projected" and receipt["recovery_required"] is False
    for cid, content in shown.items():
        if cid in {"chosen", "tiny"}:
            assert content == filled[cid]
        else:
            assert 0 < _shown_chars(_view_json(content)) < _shown_chars(_view_json(filled[cid]))


@pytest.mark.parametrize("case", ["log", "page", "beside-chosen"])
def test_a_result_gives_up_nothing_for_rows_no_cut_can_make_room_for(tmp_path, case):
    """More is needed for the next send's rows than every body this batch may cut would leave. That send is refused
    either way and older words pay for it, so the fresh, unread result stays as a caller that prices nothing shows it."""
    reserve, content = 2_000, _scene(lines=60)

    def rows():
        fresh = _page("fresh", content)[1] if case == "page" else _row("fresh", "run_command", content, args={"cmd": ["x"]})
        chosen = _row("chosen", "read_file", "chosen line\n" * 900, args={"path": "m.py", "max_lines": 900})
        return [chosen, fresh] if case == "beside-chosen" else [fresh]

    earlier, probe = [{"role": "user", "content": "x" * 200_000}], []
    _deliver(_page_ctx(tmp_path, "probe"), rows(), measured_fit(reserve=reserve, calls=probe), list(earlier))
    whole = probe[0]["estimated_input_tokens"]
    size = whole - measured_fit()([*earlier], [])["estimated_input_tokens"]

    def shown(name, tail):
        messages, trace = _deliver(_page_ctx(tmp_path, name), rows(),
                                   measured_fit(window=whole + reserve + 100, reserve=reserve, tail=tail), list(earlier))
        return messages[-1]["content"], trace

    plain, _trace = shown("unpriced", None)
    kept, trace = shown("priced", 2 * size)
    assert "RESULT_VIEW_JSON=" not in plain and kept == plain
    assert trace["tool_result_delivery"][0]["status"] == "minimum_view_unfit", "the refusal ahead is on the receipt"
    cut, _trace = shown("cut", size // 8)  # where a cut does make the room, it is made
    assert "RESULT_VIEW_JSON=" in cut


@pytest.mark.parametrize("case", ["small", "within-share", "chosen", "chosen-and-tiny", "unknown-window"])
def test_a_batch_that_cannot_fill_the_window_asks_for_no_price(tmp_path, case):
    """That price measures the whole request again and reads the task, wallet, settings and room stores. A small result
    with room to spare, output its share holds far from the window, a chosen form, even at the window's last token,
    and any output on an unknown window are delivered exactly as they were, and none of them asks for it."""
    reserve, log = 2_000, _row("log", "run_command", "log line\n" * 100_000, args={"cmd": ["x"]})
    chosen = _row("chosen", "read_file", "x" * 120_000, args={"path": "m.py", "max_lines": 600})
    rows = {"small": [_row("s", "run_command", "small\n" * 600, args={"cmd": ["x"]})], "within-share": [log],
            "unknown-window": [log], "chosen": [chosen],
            "chosen-and-tiny": [chosen, _row("tiny", "run_command", "ok", args={"cmd": ["y"]})]}[case]
    probe = []
    _deliver(_ctx(tmp_path), copy.deepcopy(rows), measured_fit(reserve=reserve, calls=probe))
    whole = probe[0]["estimated_input_tokens"] + reserve
    window = {"small": whole + 5_000, "within-share": whole, "unknown-window": None}.get(case, whole)
    plain = measured_fit(window=window, reserve=reserve, target=30_000 if window is None else None)

    def unasked(pending=0):
        raise AssertionError("this batch asked for the next send's price")

    (before, old), (after, new) = (_deliver(_ctx(tmp_path), copy.deepcopy(rows), fit) for fit in (
        plain, lambda messages, schemas: {**plain(messages, schemas), "send_tail": unasked}))
    assert [m["content"] for m in before] == [m["content"] for m in after]
    assert ("tool_result_delivery" in new) is ("tool_result_delivery" in old) is (case in {"within-share", "unknown-window"})


def test_the_page_line_is_counted_in_its_view_and_changes_no_range_or_reader():
    """The line belongs to the delivered view (its length counted), says exactly what is retained and readable, and
    leaves every range, digest and reader unchanged. A cut that knows only the tool's name (voice's fallback range)
    renders it for the file reader alone."""
    text = _page("page", _scene())[0]
    ref = {"root": "artifact_store", "path": "exact/page.txt", "read": {"tool": "read_file"}}
    plain, plain_view = render_result_view(text, head_chars=900, tail_chars=300, tool_name="read_file",
                                           source_ref=ref, page=False)
    marked, view = render_result_view(text, head_chars=900, tail_chars=300, tool_name="read_file", source_ref=ref)
    assert marked == PAGE_CUT_NOTICE + "; read_omitted in RESULT_VIEW_JSON reads the omitted part.]\n" + plain
    assert view == {**plain_view, "text_chars": len(marked)} and view["read_omitted"]["start_char"] == 900
    unread, unread_view = render_result_view(text, head_chars=900, tail_chars=300, tool_name="read_file",
                                             source_ref=ref, reader_available=False)
    assert unread.startswith(PAGE_CUT_NOTICE + ".]\n" + text[:900]) and "read_omitted" not in unread_view
    unsaved = render_result_view(text, head_chars=900, tail_chars=300, tool_name="read_file")[0]
    assert unsaved.startswith(PAGE_CUT_UNSAVED + "\n" + text[:900]) and FULL_SOURCE_UNAVAILABLE in unsaved
    assert render_result_view(text, head_chars=len(text), tail_chars=0, tool_name="read_file") == (text, None)
    command = render_result_view(text, head_chars=900, tail_chars=300, tool_name="run_command")[0]
    assert RESULT_VIEW_MARKER in unsaved and RESULT_VIEW_MARKER in command and command.startswith(text[:900])


@pytest.mark.parametrize("saved", [True, False], ids=["saved", "unsaved"])
@pytest.mark.parametrize("page_text,edge,plain,prefix,window,reserve", [
    ("version = 1\n", 16_000, 160_000, 23_200, 8_000, 1_000), ("ok\n", 25_000, 400_000, 240_000, 80_000, 8_192),
], ids=["neon", "astra"])
def test_a_tiny_whole_page_leaves_the_log_beside_it_to_its_share(
        tmp_path, monkeypatch, saved, page_text, edge, plain, prefix, window, reserve):
    """A page no longer than its own cut view is whole at its share and is no page to grow; the log beside it, denser
    at both ends than on average, settles into its eighth as before (a give-back once stalled on such a page and left
    the log over the window, minimum_view_unfit). A copy that fails to save changes nothing of that."""
    if not saved:
        def _boom(*_a, **_k):
            raise OSError("disk full")
        monkeypatch.setattr(artifacts, "store_actor_source_bytes", _boom)
    small, page = _page("small", page_text, where=tmp_path)
    log = _row("log", "run_command", "\\" * edge + "a" * plain + "\\" * edge, args={"cmd": ["x"]})
    calls = []
    messages, trace = _deliver(_page_ctx(tmp_path, "tiny"), [page, log],
                               measured_fit(window=window, reserve=reserve, calls=calls, tail=0),
                               [{"role": "user", "content": "x" * prefix}])
    receipt = trace["tool_result_delivery"][0]
    assert next(m["content"] for m in messages if m.get("tool_call_id") == "small") == small
    assert receipt["status"] == "projected" and receipt["recovery_required"] is False
    assert len(calls) == receipt["measurements"] and "page_growth_tokens" not in receipt
    assert receipt["unsolicited_body_tokens"] <= receipt["unsolicited_allowance_tokens"]
    assert measured_fit(window=window, reserve=reserve)(messages, [])["estimated_input_tokens"] + reserve <= window
    assert trace["tool_calls"][1]["result_source_status"] == ("ready" if saved else "source_unavailable")


def test_a_page_grows_into_what_the_batch_leaves_once_the_rest_has_settled(tmp_path):
    """The escaped ends of a chosen command view price the unasked rest at nothing, so the first allocation hands the
    log and the page all they have and both must shrink. The page grows only after that, into the room the settled
    batch leaves: whole, with its middle line. The chosen ends stay exact, and the log keeps the share it has beside
    an untyped read of the same text."""
    content, log_shown = _scene(), {}
    for typed in (True, False):
        text, page = _page("page", content, where=tmp_path, typed=typed)
        rows = [_row("chosen", "run_command", "\\" * 4_000 + "a" * 400_000 + "\\" * 4_000,
                     args={"cmd": ["x"], "view_head_chars": 4_000, "view_tail_chars": 4_000}),
                _row("log", "run_command", "b" * 120_000, args={"cmd": ["y"]}), page]
        calls = []
        messages, trace = _deliver(_page_ctx(tmp_path, f"settle-{typed}"), rows,
                                   measured_fit(window=80_000, reserve=8_192, calls=calls, tail=0),
                                   [{"role": "user", "content": "a" * 170_000}])
        receipt, by_id = trace["tool_result_delivery"][0], {m.get("tool_call_id"): m["content"] for m in messages}
        assert receipt["status"] == "projected" and len(calls) == receipt["measurements"]
        assert measured_fit(window=80_000, reserve=8_192)(messages, [])["estimated_input_tokens"] + 8_192 <= 80_000
        chosen = _view_json(by_id["chosen"])
        total = chosen["complete_chars"]
        assert chosen["shown_ranges"] == [[0, 4_000], [total - 4_000, total]]
        assert (by_id["page"] == text) is typed and ("B-214" in by_id["page"]) is typed
        log_shown[typed] = _shown_chars(_view_json(by_id["log"]))
    assert log_shown[True] >= log_shown[False] * 0.97  # other output is not displaced


@pytest.mark.parametrize("case", ["whole", "chosen", "settled"])
def test_a_mixed_batch_does_not_spend_a_density_change_as_body_room(tmp_path, monkeypatch, case):
    """A 30k witness at 1.2 stops applying above 60k raw. That discount on the prefix is not room for a log."""
    from dataclasses import replace

    from ouroboros import capability_evidence as ce, loop
    from tests._context_fit_fixtures import _plan, _projection

    frame = replace(_plan(preferred="nano", window=80_000), nano_projection=_projection("nano"),
                    output_reserve_tokens=8_192, view_kind="owner_turn",
                    density_scope="tokenizer-v1:endpoint:synthetic")
    witness = {"prompt_chars": 120_000, "prompt_tokens": 36_000,
               "route_fp": frame.route_fp, "basis": ce.MAIN_DENSITY_BASIS,
               "view_kind": frame.view_kind, "observed_at": ce.utc_now_iso()}
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})
    monkeypatch.setattr(ce, "_read", lambda _root: {"token_density": {frame.density_scope: {"pairs": [witness]}}})
    if case == "whole":
        prefix, log = 235_000, "b" * 24_000
        text, page = _page("page", "a" * 24_000, where=tmp_path)
    elif case == "chosen":
        prefix, log = 158_000, "b" * 60_000
        text, page = _page("page", _scene(lines=900, marker=450), where=tmp_path,
                           args={"path": "scene.py", "max_lines": 900})
    else:
        prefix, log = 180_000, "\\" * 20_000 + "b" * 60_000 + "\\" * 20_000
        text = "\\" * 8_000 + "a" * 8_000 + "\\" * 8_000
        page = _row("page", "run_command", text,
                    args={"cmd": ["y"], "view_head_chars": 8_000, "view_tail_chars": 8_000})

    calls = []

    def fit(messages, schemas):
        measured = loop._measure_main_context_view(frame, messages, schemas, "nano", "", "round:1")
        calls.append(measured)
        return {**measured, "send_tail": lambda pending: (0, measured["measurement_density"])}

    messages, trace = _deliver(_page_ctx(tmp_path, case),
        [page, _row("log", "run_command", log, args={"cmd": ["x"]})], fit,
        [*frame.messages_for("nano"), {"role": "user", "content": "x" * prefix}])
    whole, minimum = calls[:2]
    assert minimum["measurement_density"] == 1.2 and whole["measurement_density"] == 1.0
    assert minimum["raw_input_tokens"] <= 60_000 < whole["raw_input_tokens"]
    assert minimum["anchor_input_tokens"] is whole["anchor_input_tokens"] is None
    by_id = {row["tool_call_id"]: row["content"] for row in messages if "tool_call_id" in row}
    assert by_id["log"] != log
    receipt = trace["tool_result_delivery"][0]
    allowance = receipt["unsolicited_allowance_tokens"]
    assert receipt["status"] == "projected" and len(calls) == receipt["measurements"]
    assert 0 < receipt["unsolicited_body_tokens"] <= allowance
    if case == "settled":
        # A shortened command and the log still cross the witness boundary after the first render.
        trial, baseline = calls[5:7]
        assert _view_json(by_id["page"])["shown_ranges"] == [[0, 8_000], [len(text) - 8_000, len(text)]]
        assert len(calls) > 7
    else:
        trial, baseline = whole, minimum if case == "whole" else calls[2]
        assert by_id["page"] == text
    assert trial["measurement_density"] == 1.0 and baseline["measurement_density"] == 1.2
    assert trial["estimated_input_tokens"] + 8_192 <= 80_000
    assert trial["estimated_input_tokens"] - baseline["estimated_input_tokens"] <= allowance
    assert trial["raw_input_tokens"] - baseline["raw_input_tokens"] > allowance
    sent = fit(messages, [])
    assert sent["estimated_input_tokens"] + sent["response_reserve_tokens"] <= sent["capacity_total_tokens"]


@pytest.mark.parametrize("case", ["one-witness", "two-witnesses", "mixed", "cut-unsaved-low", "send-crosses-step",
                                  "short-page"])
def test_growing_a_file_reprices_ordinary_output_on_the_candidate_kept(tmp_path, monkeypatch, case):
    """The newer 0.65 witness expires at 52k raw. At 1.25 the same log no longer fits the eighth."""
    from dataclasses import replace
    from datetime import datetime, timedelta, timezone

    from ouroboros import capability_evidence as ce, loop
    from tests._context_fit_fixtures import _plan, _projection

    frame = replace(_plan(preferred="nano", window=80_000), nano_projection=_projection("nano"),
                    output_reserve_tokens=8_192, view_kind="owner_turn",
                    density_scope="tokenizer-v1:endpoint:synthetic")
    now = datetime.now(timezone.utc)

    def witness(raw, tokens, age):
        return dict(prompt_chars=4 * raw, prompt_tokens=tokens, route_fp=frame.route_fp,
                    basis=ce.MAIN_DENSITY_BASIS, view_kind=frame.view_kind,
                    observed_at=(now - timedelta(seconds=age)).isoformat())

    pairs = [witness(26_000, 16_900, 5)]
    if case in ("send-crosses-step", "short-page"):
        pairs = [witness(27_280, 17_732, 5)]
    if case != "one-witness":
        pairs.insert(0, witness(34_000, 42_500, 60))
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})
    monkeypatch.setattr(ce, "_read", lambda _root: {"token_density": {frame.density_scope: {"pairs": pairs}}})
    tail = 0
    if case == "cut-unsaved-low":
        def no_store(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(artifacts, "store_actor_source_bytes", no_store)
        tail = 30_000

    text, page = _page("page", "a" * 48_000, where=tmp_path)
    log = "\\" * 25_000 + "b" * 400_000 + "\\" * 25_000
    if case == "short-page":
        text, page = _page("page", "ok\n", where=tmp_path)
        log = "\\" * 5_000 + "b" * 70_000 + "\\" * 5_000
    rows = [page, _row("log", "run_command", log, args={"cmd": ["x"]})]
    if case == "mixed":
        rows += [_row("tiny", "run_command", "ok", args={"cmd": ["y"]}),
                 _row("chosen", "run_command", "c" * 12_000,
                      args={"cmd": ["z"], "view_head_chars": 1_500, "view_tail_chars": 500})]
    trials, crossings = [], []

    def fit(messages, schemas):
        measurement = loop._measure_main_context_view(frame, messages, schemas, "nano", "", "round:1")

        def price(pending=0):
            if case not in ("send-crosses-step", "short-page"):
                return tail, measurement["measurement_density"]
            # The extra facts can change the comparable witness after the ordinary share has settled.
            extra = {"role": "user", "content": "x" * 1_072}
            sent = loop._measure_main_context_view(frame, [*messages, extra], schemas, "nano", "", "round:1")
            if sent["measurement_density"] > measurement["measurement_density"]:
                crossings.append(sent["raw_input_tokens"])
            return sent["estimated_input_tokens"] - measurement["estimated_input_tokens"], sent["measurement_density"]

        if case == "cut-unsaved-low":
            measurement.update(target_input_tokens=20_000, target_total_tokens=None)
        trials.append(messages)
        return {**measurement, "send_tail": price}

    prefix = 177_440 if case == "short-page" else 132_000
    messages, trace = _deliver(_page_ctx(tmp_path, "final-price"), rows, fit,
        [*frame.messages_for("nano"), {"role": "user", "content": "x" * prefix}])
    receipt = trace["tool_result_delivery"][0]
    by_id = {row["tool_call_id"]: row["content"] for row in messages if "tool_call_id" in row}
    log_view = _view_json(by_id["log"])
    empty = next(row["content"] for trial in trials for row in trial
                 if row.get("tool_call_id") == "log" and RESULT_VIEW_MARKER in row["content"]
                 and not _view_json(row["content"])["shown_ranges"]
                 and _view_json(row["content"])["delivery"] == log_view["delivery"])
    assert len(trials) == receipt["measurements"]
    # Independently reprice the log, holding every other byte fixed at delivery.
    sent = fit(messages, [])
    beside = fit([{**row, "content": empty} if row.get("tool_call_id") == "log" else row for row in messages], [])
    tail, rate = sent["send_tail"]()
    cost = math.ceil(sent["raw_input_tokens"] * rate) - math.ceil(beside["raw_input_tokens"] * rate)
    assert 0 < cost <= receipt["unsolicited_allowance_tokens"] == 10_000
    assert receipt["unsolicited_body_tokens"] == cost
    assert sent["estimated_input_tokens"] + 8_192 + tail <= 80_000
    if case in ("one-witness", "two-witnesses"):
        assert by_id["page"] == text and rate == (1.25 if case == "two-witnesses" else 1.0)
    elif case in ("send-crosses-step", "short-page"):
        assert by_id["page"] == text and crossings
    elif case == "mixed":
        assert by_id["page"] == text and by_id["tiny"] == "ok"
        assert _view_json(by_id["chosen"])["shown_ranges"] == [[0, 1_500], [11_500, 12_000]]
    else:
        assert by_id["page"].startswith(PAGE_CUT_UNSAVED) and FULL_SOURCE_UNAVAILABLE in by_id["log"]
        assert receipt["target_excess_tokens"] > 0


@pytest.mark.parametrize("chosen", [False, True])
def test_next_send_bounds_a_log_that_would_return_early(tmp_path, chosen):
    text, page = _page("page", "ok\n", where=tmp_path)
    rows = [page, _row("log", "run_command", "b" * 12_000, args={"cmd": ["x"]})]
    if chosen:
        rows.append(_row("chosen", "run_command", "c" * 7_000,
                         args={"cmd": ["y"], "view_head_chars": 7_000, "view_tail_chars": 0}))
    quotes = []

    def fit(messages, schemas):
        raw = sum(len(row["content"]) for row in messages)
        before = math.ceil(raw * 0.65)

        def price(pending=0):
            quotes.append(raw)
            rate = 1.25 if raw + 2_000 >= 50_000 else 0.65
            return math.ceil((raw + 2_000) * rate) - before, rate

        return dict(raw_input_tokens=raw, estimated_input_tokens=before, measurement_density=0.65,
                    response_reserve_tokens=8_192, capacity_total_tokens=80_000, send_tail=price)

    initial = [{"role": "user", "content": "x" * (32_000 if chosen else 39_000)}]
    messages, trace = _deliver(_page_ctx(tmp_path, "early"), rows, fit, initial)
    shown = {r["tool_call_id"]: r["content"] for r in messages if "tool_call_id" in r}
    assert shown["page"] == text and (not chosen or shown["chosen"] == "c" * 7_000)
    view = _view_json(shown["log"])
    floor, _ = render_result_view("b" * 12_000, head_chars=0, tail_chars=0, tool_name="run_command",
                                  source_ref=_source_ref(shown["log"]), facts=view["facts"], delivery=view["delivery"])
    raw = sum(len(r["content"]) for r in messages)
    assert raw in quotes and view["shown_ranges"]
    rate = 1.25 if raw + 2_000 >= 50_000 else 0.65
    marginal = math.ceil(raw * rate) - math.ceil((raw - len(shown["log"]) + len(floor)) * rate)
    receipt = trace["tool_result_delivery"][0]
    assert 0 < marginal <= receipt["unsolicited_allowance_tokens"] == 10_000
    assert receipt["unsolicited_body_tokens"] == marginal


@pytest.mark.parametrize("extra, grows, log", [
    pytest.param(10_000, True, "b" * 15_000, id="spare-room"),
    pytest.param(29_000, False, "b" * 15_000, id="growth-rejected"),
    pytest.param(29_000, False, "ok", id="irreducible-log"),
    pytest.param(29_000, False, None, id="page-only"),
])
def test_a_rejected_page_growth_shares_the_eighth_at_the_next_sends_rate(tmp_path, extra, grows, log):
    """Only a successful growth exempts the file from the log's allowance. Both renderings cross the density step."""
    text, page = _page("page", "a" * 11_000 + "MIDDLE" + "a" * 11_000)
    batch = [page] if log is None else [page, _row("log", "run_command", log, args={"cmd": ["x"]})]
    initial = [{"role": "user", "content": "x" * 10_000}]
    whole_quotes = []

    def density(raw):
        return 0.65 if raw < 48_000 else 1.25

    def fit(messages, schemas):
        raw = sum(len(m["content"]) for m in messages)
        before = math.ceil(raw * density(raw))

        def price(pending):
            rate = density(raw + extra)
            wire = math.ceil((raw + extra) * rate)
            if messages[1]["content"] == text:
                whole_quotes.append(wire + 8_192)
            return wire - before, rate

        return dict(raw_input_tokens=raw, estimated_input_tokens=before, measurement_density=density(raw),
                    send_tail=price, response_reserve_tokens=8_192, capacity_total_tokens=80_000)

    rows, receipt = project_tool_result_batch(
        batch, initial, [],
        drive_root=tmp_path, task_id="mixed-growth", fit_candidate=fit, policy="measured_frame")
    assert len(rows) == len(batch)
    assert whole_quotes and (min(whole_quotes) <= 80_000) is grows
    assert ("page_growth_tokens" in receipt) is grows and (rows[0]["result"] == text) is grows
    assert ("MIDDLE" in rows[0]["result"]) is grows
    raw = len(initial[0]["content"]) + sum(len(row["result"]) for row in rows)
    rate = density(raw + extra)
    assert math.ceil((raw + extra) * rate) + 8_192 <= 80_000
    removed = 0
    for i, (row, full) in enumerate(zip(rows, (text, log))):
        if (i == 0 and grows) or (i == 1 and log == "ok"):
            assert row["result"] == full
            continue
        view = row["result_source_view"]
        assert view["shown_ranges"]
        floor, _ = render_result_view(full, head_chars=0, tail_chars=0, tool_name=row["fn_name"], page=i == 0,
                                      source_ref=row["result_source_ref"], facts=view["facts"], delivery=view["delivery"])
        removed += len(row["result"]) - len(floor)
    expected = math.ceil(raw * rate) - math.ceil((raw - removed) * rate)
    assert 0 < expected == receipt["unsolicited_body_tokens"] <= receipt["unsolicited_allowance_tokens"] == 10_000


@pytest.mark.parametrize("extra, log, chosen_chars", [
    pytest.param(10_000, None, 10_000, id="pair-fits"),
    pytest.param(29_000, None, 10_000, id="pair-overflows"),
    pytest.param(10_000, "b" * 2_000, 10_000, id="triple-fits"),
    pytest.param(29_000, "b" * 2_000, 10_000, id="triple-second-shortcut"),
    pytest.param(29_000, "ok", 1_000, id="triple-first-shortcut"),
])
def test_rejected_whole_page_beside_a_chosen_form_keeps_the_send_price(tmp_path, extra, log, chosen_chars):
    """The chosen form stays whole; both whole-return shortcuts must price the batch as sent."""
    text, page = _page("page", "a" * 6_500 + "MIDDLE" + "a" * 6_500)
    chosen = "c" * chosen_chars
    command = _row("chosen", "run_command", chosen,
                   args={"cmd": ["x"], "view_head_chars": len(chosen), "view_tail_chars": 0})
    batch = [page, command]
    if log is not None:
        batch.append(_row("log", "run_command", log, args={"cmd": ["y"]}))
    initial = [{"role": "user", "content": "x" * (24_000 - chosen_chars)}]
    quotes = []

    def rate(raw):
        return 0.65 if raw < 48_000 else 1.25

    def fit(messages, schemas):
        raw = sum(len(m["content"]) for m in messages)
        before = math.ceil(raw * rate(raw))

        def price(pending):
            after = math.ceil((raw + extra) * rate(raw + extra))
            if messages[1]["content"] == text:
                quotes.append(after + 8_192)
            return after - before, rate(raw + extra)

        return dict(raw_input_tokens=raw, estimated_input_tokens=before, measurement_density=rate(raw),
                    send_tail=price, response_reserve_tokens=8_192, capacity_total_tokens=80_000)

    rows, receipt = project_tool_result_batch(batch, initial, [], drive_root=tmp_path,
        task_id="chosen-page", fit_candidate=fit, policy="measured_frame")
    assert rows[1]["result"] == chosen and quotes
    raw = len(initial[0]["content"]) + sum(len(row["result"]) for row in rows)
    density = rate(raw + extra)
    assert math.ceil((raw + extra) * density) + 8_192 <= 80_000
    if extra == 10_000:
        assert max(quotes) <= 80_000 and [row["result"] for row in rows] == [row["result"] for row in batch]
        return
    assert min(quotes) > 80_000 and "MIDDLE" not in rows[0]["result"]
    assert rows[0]["result_source_view"]["shown_ranges"] and "page_growth_tokens" not in receipt
    assert receipt["fit"]["send_tail_tokens"] == math.ceil((raw + extra) * density) - math.ceil(raw * rate(raw))
    removed = 0
    for row, original in zip(rows[::2], [text, log]):
        if original == "ok":
            assert row["result"] == original
            continue
        view, ref = row["result_source_view"], row["result_source_ref"]
        assert artifacts.read_actor_source_bytes(tmp_path, "chosen-page", ref) == original.encode()
        floor, _ = render_result_view(original, head_chars=0, tail_chars=0, tool_name=row["fn_name"],
                                      page=row["fn_name"] == "read_file", source_ref=ref,
                                      facts=view["facts"], delivery=view["delivery"])
        removed += len(row["result"]) - len(floor)
    charge = math.ceil(raw * density) - math.ceil((raw - removed) * density)
    assert 0 < charge == receipt["unsolicited_body_tokens"] <= receipt["unsolicited_allowance_tokens"] == 10_000


@pytest.mark.parametrize("chosen_chars, log", [(10_000, "a\r\nb"), (20_000, "a\r\nb"), (20_000, None)])
@pytest.mark.parametrize("extra", [10_000, 29_000])
def test_the_next_send_is_priced_even_when_only_the_chosen_body_has_width(tmp_path, chosen_chars, log, extra):
    text, page = _page("page", "ok")
    chosen = "c" * chosen_chars
    batch = [page, _row("chosen", "run_command", chosen,
                       args={"cmd": ["x"], "view_head_chars": chosen_chars, "view_tail_chars": 0})]
    if log is not None:
        batch.append(_row("log", "run_command", log, args={"cmd": ["y"]}))
    initial = [{"role": "user", "content": "x" * (39_004 - chosen_chars - len(log or ""))}]
    quotes = []

    def fit(messages, schemas):
        raw = sum(len(m["content"]) for m in messages)
        before = math.ceil(0.65 * raw)

        def price(pending):
            after = math.ceil((raw + extra) * 1.25)
            quotes.append((pending, after + 8_192))
            return after - before, 1.25

        return dict(raw_input_tokens=raw, estimated_input_tokens=before, measurement_density=0.65,
                    send_tail=price, response_reserve_tokens=8_192, capacity_total_tokens=80_000)

    rows, receipt = project_tool_result_batch(batch, initial, [], drive_root=tmp_path,
        task_id="minimum-page", fit_candidate=fit, policy="measured_frame")
    assert [row["result"] for row in rows] == [text, chosen] + ([] if log is None else [log])
    total = math.ceil((39_004 + len(text) + extra) * 1.25) + 8_192
    assert (len(batch), total) in quotes
    if total > 80_000:
        assert receipt["status"] == "minimum_view_unfit" and receipt["recovery_required"]
    else:
        assert receipt["status"] == "complete" and not receipt.get("recovery_required")


@pytest.mark.parametrize("ordinary", ["a", "\\"], ids=["flat", "escaped"])
def test_a_page_the_window_cuts_beside_dense_output_takes_the_room_it_leaves(tmp_path, ordinary):
    """A page longer than the window grows at its own measured cost, not at the batch's mixed rate, so beside a
    denser log the batch ends within one percent of the window rather than thousands of tokens short of it."""
    page = _page("page", _scene(lines=2_000), where=tmp_path)[1]
    calls = []
    messages, trace = _deliver(_page_ctx(tmp_path, f"room-{ord(ordinary)}"),
                               [page, _row("log", "run_command", ordinary * 400_000, args={"cmd": ["x"]})],
                               measured_fit(window=14_000, reserve=1_000, calls=calls, tail=0))
    receipt, by_id = trace["tool_result_delivery"][0], {m.get("tool_call_id"): m["content"] for m in messages}
    sent = measured_fit(window=14_000, reserve=1_000)(messages, [])["estimated_input_tokens"] + 1_000
    assert 14_000 - 140 < sent <= 14_000 and receipt["page_growth_tokens"] > 0
    assert receipt["status"] == "projected" and len(calls) == receipt["measurements"]
    assert by_id["page"].startswith(PAGE_CUT_NOTICE)
    rows_by_id = {row["tool_call_id"]: row for row in trace["tool_calls"]}
    assert rows_by_id["page"]["result_source_view"]["delivery"]["limiters"] == ["physical_pressure"]
    assert "unsolicited_share" in rows_by_id["log"]["result_source_view"]["delivery"]["limiters"]


@pytest.mark.parametrize("price", [None, lambda pending: None], ids=["no-price", "unpriced-send"])
def test_a_page_whose_next_send_is_not_priced_keeps_the_unasked_share(tmp_path, price):
    """Where the caller prices none of the rows its next send adds (Live, a GigaChat route) or cannot price them this
    time, an unasked page keeps the eighth as before, though the window would hold it whole."""
    content = _scene()

    def rows():
        return [_page("page", content, where=tmp_path)[1]]

    plain = measured_fit(window=_window_for(tmp_path, rows, 2_000, 100), reserve=2_000)

    def fit(messages, schemas):
        return {**plain(messages, schemas), **({"send_tail": price} if price else {})}

    messages, trace = _deliver(_page_ctx(tmp_path, "unpriced"), rows(), fit)
    assert messages[0]["content"].startswith(PAGE_CUT_NOTICE)
    assert "page_growth_tokens" not in trace["tool_result_delivery"][0]
    assert trace["tool_calls"][0]["result_source_view"]["delivery"]["limiters"] == ["unsolicited_share"]


@pytest.mark.parametrize("saved,with_tiny", [(True, False), (True, True), (False, True)],
                         ids=["single", "batch", "unsaved"])
def test_unpriced_page_receipt_counts_its_ordinary_body(tmp_path, monkeypatch, saved, with_tiny):
    """A tiny neighbor has zero removable cost. That is not the cost of the batch if the page never grew."""
    if not saved:
        def no_store(*_args, **_kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(artifacts, "store_actor_source_bytes", no_store)
    text, page = _page("page", _scene(), where=tmp_path)
    rows = [page]
    if with_tiny:
        rows.append(_row("tiny", "run_command", "ok", args={"cmd": ["x"]}))
    plain = measured_fit(window=14_000, reserve=1_000)

    def measure(messages, schemas):
        fit = plain(messages, schemas)
        raw = fit["raw_input_tokens"]
        rate = 1.0 if raw < 800 else 1.25
        return {**fit, "measurement_density": rate, "estimated_input_tokens": math.ceil(raw * rate),
                "send_tail": lambda pending: None}

    messages, trace = _deliver(_page_ctx(tmp_path, "unpriced-receipt"), rows, measure)
    receipt, page_trace = trace["tool_result_delivery"][0], trace["tool_calls"][0]
    view = _view_json(messages[0]["content"])
    assert view["shown_ranges"] and view["delivery"]["limiters"] == ["unsolicited_share"]
    assert page_trace["result_source_status"] == ("ready" if saved else "source_unavailable")
    assert [row["content"] for row in messages[1:]] == (["ok"] if with_tiny else [])
    assert receipt["status"] == "projected" and "page_growth_tokens" not in receipt
    floor, _ = render_result_view(text, head_chars=0, tail_chars=0, tool_name="read_file",
                                  source_ref=page_trace.get("result_source_ref"), facts=view["facts"],
                                  delivery=view["delivery"], page=True)
    baseline = measure([{**messages[0], "content": floor}, *messages[1:]], [])
    sent = measure(messages, [])
    assert baseline["measurement_density"] == 1.0 and sent["measurement_density"] == 1.25
    expected = sent["estimated_input_tokens"] - math.ceil(baseline["raw_input_tokens"] * 1.25)
    assert receipt["unsolicited_body_tokens"] == expected
    assert 0 < expected <= receipt["unsolicited_allowance_tokens"]


@pytest.mark.parametrize("prefix", [28_000, 44_000], ids=["second-address", "window"])
def test_failed_page_storage_rechecks_the_batch_without_trial_addresses(tmp_path, monkeypatch, prefix):
    """A shorter failure notice picks a denser witness. A whole neighbor can now need its own saved copy."""
    _, first = _page("a", "a" * 30_000)
    original, neighbor = _page("b", "b" * 2_500)
    batch = [first, neighbor] if prefix == 28_000 else [first]
    store = artifacts.store_actor_source_bytes

    def refuse_first(*args, **kwargs):
        if kwargs["source_id"] == "a":
            raise OSError("cannot store this page")
        return store(*args, **kwargs)

    def fit(messages, schemas):
        raw = prefix + sum(len(m["content"]) for m in messages)
        rate = 1.5 if prefix + 2_000 < raw < threshold else 1.0
        return dict(raw_input_tokens=raw, estimated_input_tokens=math.ceil(raw * rate), measurement_density=rate,
                    send_tail=lambda pending: None, response_reserve_tokens=8_192, capacity_total_tokens=80_000, accepted=True)

    def project(task):
        return project_tool_result_batch(batch, [], [], drive_root=tmp_path, task_id=task,
                                         fit_candidate=fit, policy="measured_frame")

    threshold = 0
    clean, control = project("clean")
    threshold = control["fit"]["raw_input_tokens"] - 128
    assert len(batch) == 1 or clean[1]["result"] == original
    monkeypatch.setattr(artifacts, "store_actor_source_bytes", refuse_first)
    rows, receipt = project("rollback")
    assert rows[0]["result"].startswith(PAGE_CUT_UNSAVED) and "page_growth_tokens" not in receipt
    assert receipt["status"] == "projected" and 0 < receipt["unsolicited_body_tokens"] <= 10_000
    price = fit([{"content": row["result"]} for row in rows], [])
    assert price["estimated_input_tokens"] == receipt["fit"]["estimated_input_tokens"] <= 80_000 - 8_192
    if len(rows) == 2:
        assert rows[1]["result_source_status"] == "ready"
        ref = _source_ref(rows[1]["result"])
        assert artifacts.read_actor_source_bytes(tmp_path, "rollback", ref, retained=False) == original.encode()


@pytest.mark.parametrize("opened,held", [
    ("task_drive", True), ("artifact_store", True), ("runtime_data", True), ("persons_folder", False)])
def test_only_a_page_a_host_reader_may_credit_keeps_the_unasked_share(tmp_path, opened, held):
    """A host-store read may credit staged delegated output; an ordinary file may grow past the eighth."""
    task, content = "host-store", _scene()
    text = _page("page", content)[0]
    target = (tmp_path / "archive" / "task_results" / "artifacts" / task / "scene.py"
              if opened == "persons_folder" else None)
    root = "active_workspace" if target else opened

    def rows():
        return [_page("page", content, where=tmp_path, opened=root, target=target)[1]]

    window = _window_for(tmp_path, rows, 2_000, 100)
    messages, trace = _deliver(_page_ctx(tmp_path, task), rows(), measured_fit(window=window, reserve=2_000, tail=0))
    delivered, call = messages[0]["content"], trace["tool_calls"][0]
    if not held:
        assert delivered == text and "result_partial" not in call
        return
    assert delivered.startswith(text.splitlines()[0])
    assert _view_json(delivered)["read_omitted"]["tool"] == "read_file"
    assert call["result_source_view"]["delivery"]["limiters"] == ["unsolicited_share"]


@pytest.mark.parametrize("placement", ["own", "shared", "former", "workspace_copy", "unawaited"])
@pytest.mark.parametrize("ledger", ["hold", "wake"])
def test_only_the_awaited_source_keeps_the_batch_at_its_unasked_share(tmp_path, monkeypatch, placement, ledger):
    """Even the correct filename, parent directories and bytes in a workspace copy leave both pages room to grow."""
    from ouroboros import delegate_output

    ctx = _page_ctx(tmp_path, "host-store")
    own, shared = tmp_path / "execution", tmp_path / "shared"
    ctx.drive_root, ctx.budget_drive_root = own, shared
    owner = ctx.task_id
    former = shared / "task_drives" / owner
    store = {"shared": shared, "former": former}.get(placement, own)
    monkeypatch.setattr(delegate_output, "_READ_COVERAGE", {})
    content = json.dumps({"held": [{"task_id": "kid", "identity": "stop-1"}], "note": _scene().splitlines()}, indent=2)
    data = content.encode()
    ref = artifacts.store_actor_source_bytes(store, owner, category="tool_results", source_id=ledger,
                                             data=data, extension="txt")
    saved = artifacts.task_artifact_dir_path(store, owner) / ref["path"]
    target = ctx.repo_dir / "archive" / "task_results" / "artifacts" / owner / ref["path"] if placement == "workspace_copy" else saved
    key = f"{ref['path']}|{ref['sha256']}"
    pending = {key: {**ref, "order": 1}} if placement != "unawaited" else {}
    state = "_held_dependency_sources" if ledger == "hold" else "_wake_sources"
    setattr(ctx, state, pending)

    def page(path):
        # Use the normal batch consumer with the same raw-byte stamp as read_file and the same typed/published view.
        text, row = _page("kept", content, target=path)
        path.write_bytes(data)  # match the read's raw bytes across POSIX and Windows newline modes
        view = row["tool_result"].meta["read_view"]
        view["source_revision"] = hashlib.sha256(path.read_bytes()).hexdigest()
        row["result_meta"]["tool_result_meta"] = {"read_view": view}
        return text, row

    full, first = page(target)
    adjacent, second = _page("adjacent", _scene(350), where=tmp_path)
    assert saved.read_bytes() == target.read_bytes() == data and target.name == saved.name
    reserve = 2_000
    window = measured_fit()([{"role": "tool", "tool_call_id": row["tool_call_id"], "content": row["result"]}
                             for row in (first, second)], [])["estimated_input_tokens"] + reserve + 500
    shown, trace = _deliver(ctx, [first, second], measured_fit(window=window, reserve=reserve, tail=0))
    if placement in {"workspace_copy", "unawaited"}:
        assert [message["content"] for message in shown] == [full, adjacent]
        assert not any(row.get("result_partial") for row in trace["tool_calls"])
    else:
        assert all(row["result_partial"] for row in trace["tool_calls"])
        assert all(_view_json(message["content"])["delivery"]["limiters"] == ["unsolicited_share"] for message in shown)
    assert getattr(ctx, state) == pending  # neither a partial original nor the whole copy completes the source
    if pending:
        _deliver(ctx, [page(saved)[1]], measured_fit())
        assert getattr(ctx, state) == {}
        if ledger == "hold":
            assert ctx._held_dependencies_seen == {"kid": "stop-1"}


def test_a_cut_page_names_no_read_its_actor_cannot_make(tmp_path):
    """A Presence actor whose ceiling reads the workspace but not the retained copies is told the copy exists and is
    handed no call it cannot make (``source_reader``); the page still takes the window, and says it is cut."""
    from tests._tool_result_delivery_shared import read_ceiling

    content, reserve = _scene(), 2_000
    text = _page("page", content)[0]
    window = _window_for(tmp_path, lambda: [_page("page", content, where=tmp_path)[1]], reserve, -(len(text) // 16))
    ctx = _page_ctx(tmp_path, "ceiling")
    ctx.task_contract = {"capability_ceiling": read_ceiling(roots=("active_workspace",))}
    messages, trace = _deliver(ctx, [_page("page", content, where=tmp_path)[1]],
                               measured_fit(window=window, reserve=reserve, tail=0))
    delivered = messages[0]["content"]
    assert delivered.startswith(PAGE_CUT_NOTICE + ".]\n") and "no read of this copy" in delivered
    assert "read_omitted" not in _view_json(delivered) and "read" not in _source_ref(delivered)
    assert trace["tool_calls"][0]["result_source_view"]["delivery"]["limiters"] == ["physical_pressure"]


@pytest.mark.parametrize("bindings,omitted_ok,start_ok", [
    ({}, True, True), ({"max_chars": 190}, False, True), ({"start_line": 2}, False, False),
    ({"root": "task_drive"}, False, False), (None, True, False),
    ({"end_line": 1}, False, True), ({"end_char": 5}, False, False),
    ({"end_line": len(_page("page", _scene())[0].splitlines())}, True, True),
], ids=["granted", "bound-short-page", "bound-later-line", "bound-other-root", "bound-omission",
        "end-line-conflict", "end-char", "end-line-fit"])
def test_a_cut_page_under_a_ceiling_names_each_read_its_dispatch_makes(tmp_path, bindings, omitted_ok, start_ok):
    """A ceiling can permit a read from the start and not the omitted span, or the reverse."""
    from ouroboros.tools.registry_core import _presence_bound_args
    from tests._tool_result_delivery_shared import read_ceiling

    content, reserve = _scene(), 2_000
    text = _page("page", content)[0]
    window = _window_for(tmp_path, lambda: [_page("page", content, where=tmp_path)[1]], reserve, -(len(text) // 16))
    if bindings is None:
        initial, _ = _deliver(_page_ctx(tmp_path, "initial"), [_page("page", content, where=tmp_path)[1]],
                              measured_fit(window=window, reserve=reserve, tail=0))
        bindings = {"start_char": _view_json(initial[0]["content"])["omitted_ranges"][0][0]}
    ctx = _page_ctx(tmp_path, "bound")
    ctx.task_contract = {"capability_ceiling": read_ceiling(bindings=bindings.items(),
                                                           roots=("artifact_store", "task_drive"))}
    messages, trace = _deliver(ctx, [_page("page", content, where=tmp_path)[1]],
                               measured_fit(window=window, reserve=reserve, tail=0))
    delivered, view = messages[0]["content"], _view_json(messages[0]["content"])
    assert trace["tool_calls"][0]["result_source_view"]["delivery"]["limiters"] == ["physical_pressure"]
    assert trace["tool_result_delivery"][0]["recovery_required"] is False and "B-214" not in delivered
    source = _source_ref(delivered)
    assert ("read_omitted" in view) is omitted_ok and ("read" in source) is start_ok
    assert ("no read of this copy" in delivered) is (not omitted_ok and not start_ok)
    assert ("read_omitted" in delivered.splitlines()[0]) is omitted_ok
    if omitted_ok:
        args = dict(view["read_omitted"])
        assert args.pop("tool") == "read_file"
        effective, refusal = _presence_bound_args(ctx, "read_file", dict(args))
        assert not {"end_line", "end_char"} & args.keys()
        assert not refusal and effective == {**args, **bindings} and "B-214" in _read_file(ctx, **effective)
        (start, end), = view["omitted_ranges"]
        assert ctx.last_read_view["source_start_char"] == start and ctx.last_read_view["source_end_char"] == end
    if start_ok:
        args = source["read"]["arguments"]
        effective, refusal = _presence_bound_args(ctx, "read_file", dict(args))
        assert not {"end_line", "end_char"} & args.keys()
        assert not refusal and effective == {**args, **bindings}
        read = _read_file(ctx, **effective)
        assert "TOOL_ARG_ERROR" not in read
        if bindings.get("end_line") == 1:  # only the original header, not the first line of the file
            assert ctx.last_read_view["source_end_char"] == len(text.splitlines(keepends=True)[0])
        else:
            assert "value_001" in read
        assert ctx.last_read_view["source_start_char"] == 0
        if "max_chars" in bindings:
            assert ctx.last_read_view["source_end_char"] == bindings["max_chars"]


def test_a_page_whole_on_its_saved_copy_keeps_no_cut_of_its_stand_in(tmp_path, monkeypatch):
    """A page measured as a cut on its stand-in address that renders whole on its saved copy (here forced: the
    anti-growth floor) is published whole with none of that cut's partial flag, source or view, and the batch is
    priced as delivered. The initial whole measurement can be reused; the last trial may be a different view."""
    from ouroboros import loop_tool_execution, tool_result_delivery as delivery

    kept = {}

    def observe(*args, **kwargs):
        rows, receipt = project_tool_result_batch(*args, **kwargs)
        kept.update(receipt["fit"])
        return rows, receipt

    monkeypatch.setattr(loop_tool_execution, "project_tool_result_batch", observe)

    real = delivery.render_result_view

    def floor_on_saved(text, **kwargs):
        ref = kwargs.get("source_ref") or {}
        if ref and (artifacts.task_artifact_dir_path(tmp_path, "floor") / ref["path"]).is_file():
            return text, None
        return real(text, **kwargs)

    content, reserve = _scene(), 2_000
    text = _page("page", content)[0]
    window = _window_for(tmp_path, lambda: [_page("page", content, where=tmp_path)[1]], reserve, -(len(text) // 16))
    monkeypatch.setattr(delivery, "render_result_view", floor_on_saved)
    calls = []
    messages, trace = _deliver(_page_ctx(tmp_path, "floor"), [_page("page", content, where=tmp_path)[1]],
                               measured_fit(window=window, reserve=reserve, calls=calls, tail=0))
    row, receipt = trace["tool_calls"][0], trace["tool_result_delivery"][0]
    assert messages[0]["content"] == text and receipt["partial"] == []
    assert not {"result_partial", "result_source_ref", "result_source_status", "result_source_view"} & row.keys()
    assert len(calls) == receipt["measurements"] and receipt["recovery_required"] is True
    assert kept["estimated_input_tokens"] == measured_fit(window=window)(messages, [])["estimated_input_tokens"]


def test_page_growth_keeps_only_a_measured_fit_priced_on_the_candidate_kept():
    """``_grow_pages`` on a route whose density is 1.2 below 10,000 raw tokens and 1.0 above. Growth aims from the
    settled batch at the denser rate, so its first aim fits; the plain token difference (6,400 for 32,000 chars)
    would have aimed into the dense step at 11,865 tokens. The kept candidate is a measured one, with the rows of
    the next send priced on it. Without that price, or without room, the settled batch stays."""
    from ouroboros.tool_result_delivery import _grow_pages

    tried = []

    def measure(chars, price=True):
        raw = 6_000 + chars // 4
        density = 1.2 if raw < 10_000 else 1.0
        return {"estimated_input_tokens": math.ceil(raw * density), "raw_input_tokens": raw,
                "measurement_density": density, "send_tail": (lambda: (50 + chars // 1_000, density)) if price else (lambda: None)}

    def attempt(price):
        def at(chars):
            tried.append(chars[0])
            return measure(chars[0], price), chars[0] - 8_000
        return at

    chars, kept = _grow_pages({0: (8_000, 40_000)}, measure(8_000), 11_200, attempt(True))
    assert tried == [40_000, 13_033] and chars == {0: 13_033}
    assert kept["estimated_input_tokens"] == 11_110 and kept["send_tail_tokens"] == 63  # 11,173 <= 11,200
    tried.clear()
    assert _grow_pages({0: (8_000, 40_000)}, measure(8_000), 11_200, attempt(False)) is None and tried == [40_000]
    assert _grow_pages({0: (8_000, 40_000)}, measure(8_000), 9_640, attempt(True)) is None  # no room past the rows


@pytest.mark.parametrize("provider,own_send,priced", [
    ("openai", True, True), ("gigachat", True, False), ("openai", False, False)], ids=["main", "gigachat", "no-send"])
def test_only_a_named_next_send_on_a_counted_route_is_priced(monkeypatch, provider, own_send, priced):
    """Only a caller that names its next send (Main's own batch, a woken wait's result) prices the rows it adds, and
    not on GigaChat, whose adapter re-encodes each function result past this count. A send that cannot be measured is
    unpriced (None), never free: no page grows past its share then, and the batch is delivered all the same."""
    from ouroboros import loop

    monkeypatch.setattr(loop, "_measure_main_context_view", lambda *_a, **_k: {"estimated_input_tokens": 10})
    ctx = SimpleNamespace(context_fit_plan=SimpleNamespace(provider=provider))
    fit = loop._measure_tool_result_batch(ctx, [], [], round_id="r", next_send=SimpleNamespace() if own_send else None)
    assert callable(fit.get("send_tail")) is priced
    if priced:  # this bare round cannot be measured: unknown, not zero
        assert fit["send_tail"]() is None
    assert loop._next_send_tail(SimpleNamespace(tools=SimpleNamespace(_ctx=SimpleNamespace())), [], 10) is None
