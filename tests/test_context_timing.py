"""Section timing and counted work of one measured window: recorded only inside its scope, errors unchanged."""
from __future__ import annotations

import gc
import threading

import pytest

from ouroboros.context_timing import (adopt, another_pass, apart, calibration, collector_rests, counted,
                                      measured_sections, section_spans, timed, timed_section)


@timed_section("demo")
def _builder(value, *, fail=False):
    if fail:
        raise RuntimeError("the section could not be built")
    return value * 2


def test_a_marked_builder_records_nothing_outside_a_measured_build():
    assert _builder(3) == 6
    assert section_spans() == {}


def test_a_measured_build_sums_each_sections_calls_and_keeps_its_errors():
    with measured_sections():
        assert _builder(1) == 2 and _builder(2) == 4
        assert timed("other", lambda: "built") == "built"
        with pytest.raises(RuntimeError, match="could not be built"):
            _builder(0, fail=True)
        spans = section_spans()
    assert set(spans["sections_ms"]) == set(spans["sections_cpu_ms"]) == {"demo", "other", "total"}
    assert spans["sections_ms"]["total"] >= max(spans["sections_ms"]["demo"], spans["sections_ms"]["other"])
    assert section_spans() == {}


def test_another_threads_build_does_not_see_this_ones_spans():
    seen = {}

    def other():
        _builder(1)
        seen["spans"] = section_spans()

    with measured_sections():
        _builder(1)
        worker = threading.Thread(target=other)
        worker.start()
        worker.join()
        assert set(section_spans()["sections_ms"]) == {"demo", "total"}
    assert seen["spans"] == {}


def test_counted_adds_up_inside_a_window_and_records_nothing_outside():
    counted("reads", 7, key="outside")
    assert section_spans() == {}
    with measured_sections():
        assert section_spans()["work"] == {}
        counted("reads")
        counted("reads", 4)
        assert section_spans()["work"] == {"reads": 5}
    assert section_spans() == {}
    with measured_sections():  # the key counted outside any window left no trace in this one
        counted("reads", key="outside")
        assert section_spans()["work"] == {"reads": 1}


def test_again_counts_only_a_repeated_key_of_the_same_verb():
    with measured_sections():
        counted("renders", key="a")
        counted("renders", key="b")
        counted("parses", key="a")  # the same key under another verb is not a repeat
        assert section_spans()["work"] == {"renders": 2, "parses": 1}
        counted("renders", 3, key="a")  # the repeat adds its whole amount to the verb and to _again
        counted("renders", 2)  # work without a key is never a repeat
        assert section_spans()["work"] == {"renders": 7, "parses": 1, "renders_again": 3}


def test_a_window_opened_inside_another_keeps_its_own_counts():
    with measured_sections():
        counted("reads", key="k")
        with measured_sections():  # a round's preparation opens the same window: nothing carries in or out
            counted("reads", key="k")
            assert section_spans()["work"] == {"reads": 1}
        counted("reads", key="k")
        assert section_spans()["work"] == {"reads": 2, "reads_again": 1}


def test_another_threads_window_does_not_see_this_ones_work():
    seen = {}

    def other():
        counted("reads")
        seen["spans"] = section_spans()

    with measured_sections():
        counted("reads")
        worker = threading.Thread(target=other)
        worker.start()
        worker.join()
        assert section_spans()["work"] == {"reads": 1}
    assert seen["spans"] == {}


def test_work_counted_apart_joins_a_measured_window_only_when_adopted():
    """Fix round 1 (Fable 1): ``apart`` keeps work run beside a window in a window of its own; ``adopt`` adds its counts
    and keys (a repeat there counts as done again) to the window being measured. Outside one, or with nothing counted
    apart, it changes nothing."""
    with apart() as holder:
        counted("reads", key="k")
    adopt(holder)  # no window is measured here: nothing to add to
    with measured_sections():
        adopt({})  # a question that never opened its window
        assert section_spans()["work"] == {}
        adopt(holder)
        counted("reads", key="k")
        assert section_spans()["work"] == {"reads": 2, "reads_again": 1}


def test_a_pass_repeated_by_design_counts_again_only_what_one_pass_repeats():
    """Fix round 2 (Carbon S1): a second pass the window makes by design (``another_pass``) adds its counts; a key counts
    as done again only when one pass repeats it, or when work after both passes does."""
    with measured_sections():
        counted("reads", key="k")
        with another_pass():
            counted("reads", key="k")  # the repeat by design
            counted("reads", key="j")  # first done in this pass
            assert section_spans()["work"] == {"reads": 3}
            counted("reads", key="j")  # done twice within that pass
        assert section_spans()["work"] == {"reads": 4, "reads_again": 1}
        counted("reads", key="k")  # done again after both passes
        counted("reads", key="j")  # done again after the pass that first did it
        assert section_spans()["work"] == {"reads": 6, "reads_again": 3}
    with another_pass():  # outside a measured window it counts nothing and fails nothing
        counted("reads", key="k")
    assert section_spans() == {}


def test_calibration_keeps_its_work_in_the_window_under_its_own_names():
    """Astra and Opus r12: work on this thread that calibrates the pass beside it (a cold local count, a minimum view's
    count) stands in the window's receipt as ``calibration.<verb>``: its totals, a nested one's named once and a
    failed one's too, while none of its repeats reads as the pass done again."""
    with measured_sections():
        counted("view_renders", key="story")
        with calibration():
            counted("view_renders", key="story")  # the pass's key: no repeat of the pass
            counted("view_renders", key="story")  # its own repeat: in its total only
            with calibration():
                counted("request_serializations", key="sample")
        with pytest.raises(OSError, match="the count failed"), calibration():
            counted("request_serializations", key="sample")
            raise OSError("the count failed")
        assert section_spans()["work"] == {"view_renders": 1, "calibration.view_renders": 2,
                                           "calibration.request_serializations": 2}
    with calibration():  # outside a measured window it counts nothing and fails nothing
        counted("view_renders", key="story")
    assert section_spans() == {}


def test_the_collector_rests_for_a_block_and_resumes_after_it():
    """The collector is off inside the block and back on after it, an exception included; a collector the host already
    switched off stays off."""
    assert gc.isenabled()
    with collector_rests():
        assert not gc.isenabled()
    assert gc.isenabled()
    with pytest.raises(RuntimeError):
        with collector_rests():
            raise RuntimeError("the build failed")
    assert gc.isenabled()
    gc.disable()
    try:
        with collector_rests():
            assert not gc.isenabled()
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_overlapping_builds_keep_the_collector_at_rest_until_the_last_one_ends():
    """Two builds of one process overlap (the server's inline turns): the first to end does not wake the collector under
    the other, and the last one out restores it, whichever order they end in."""
    assert gc.isenabled()
    for first_out, last_out in ((0, 1), (1, 0)):
        builds = collector_rests(), collector_rests()
        builds[0].__enter__()
        builds[1].__enter__()
        builds[first_out].__exit__(None, None, None)
        assert not gc.isenabled()
        builds[last_out].__exit__(None, None, None)
        assert gc.isenabled()


@pytest.mark.parametrize("realtime", [False, True])
def test_the_agent_measures_its_context_build(tmp_path, monkeypatch, realtime):
    """The agent opens the measured scope around its context build, so the receipt can carry the spans."""
    import pathlib
    import queue
    from types import SimpleNamespace

    from ouroboros import agent as agent_module, context_timing, provider_models
    from ouroboros.agent import Env, OuroborosAgent

    seen = []
    route_resolver = object()

    def build(**_kwargs):
        if realtime:
            assert _kwargs["route_resolver"] is route_resolver
        else:  # the fit's own route question, asked beside the build from inside its measured scope (W2 H4)
            from ouroboros.context_fit import RouteQuestion
            assert isinstance(_kwargs["route_resolver"], RouteQuestion)
            _kwargs["route_resolver"].asked.wait()  # its question is the fit's; nothing outlives the build here
        seen.append(context_timing._SPANS.get() is not None and not gc.isenabled())
        raise RuntimeError("stop after the context build")

    monkeypatch.setattr(agent_module, "build_llm_messages", build)
    monkeypatch.setattr(provider_models, "model_has_credentials", lambda _model: True)
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    agent = OuroborosAgent(Env(repo_dir=pathlib.Path(__file__).resolve().parents[1], drive_root=tmp_path),
                           event_queue=queue.Queue())
    if realtime:
        agent._realtime_turn = SimpleNamespace(resolve_route=route_resolver, feature={})
    monkeypatch.setattr(agent.llm, "chat", lambda **_kw: pytest.fail("no model call"))
    with pytest.raises(RuntimeError, match="stop after the context build"):
        agent._prepare_task_context({"id": "timed", "type": "task", "chat_id": 1, "text": "hi"})
    assert seen == [True]
    assert context_timing._SPANS.get() is None and gc.isenabled()


def test_a_turns_prologue_rides_on_its_first_rounds_receipt():
    """W2 H7: the restore, route rebind and tools of a resumed turn run before any round's window; the loop measures them
    and the first round's receipt names them under ``prologue`` (its total) once, and no later round again."""
    from types import SimpleNamespace
    from ouroboros.context_timing import measured_sections, section_spans, timed
    from ouroboros.llm_observability import round_receipt, round_window

    slot = SimpleNamespace(_round_prep_since=None)
    with measured_sections():
        timed("rebind.route", lambda: None)
        timed("restore.tools", lambda: None)
        slot._round_prologue = section_spans()
    with round_window(slot):
        first = round_receipt()["host_steps"]["sections_ms"]
    assert {"prologue", "prologue.rebind.route", "prologue.restore.tools"} <= set(first)
    with round_window(slot):
        assert not any(name.startswith("prologue") for name in round_receipt()["host_steps"]["sections_ms"])


def test_the_post_batch_evidence_read_rides_the_next_rounds_receipt_beside_a_waiting_start_prologue(tmp_path, monkeypatch):
    """After a batch, a retained answer's evidence read (``loop_budget._prepare_post_tool_budget_context``) runs before
    the next round's window: it rides that round's receipt as ``prologue.delivery_evidence``; a turn's own start
    prologue, not yet carried, keeps its sections and takes the read's beside them, wall and CPU, carried once; with no
    retained answer nothing is read or carried."""
    import ouroboros.loop as loop
    import ouroboros.loop_delivery as delivery_mod
    from ouroboros.llm_observability import round_receipt, round_window
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    monkeypatch.setattr(delivery_mod, "delivery_evidence_fingerprint", lambda *_a, **_k: "known-1")
    trace = {"tool_calls": [], "reasoning_notes": []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    slot = registry._ctx
    loop._prepare_post_tool_budget_context(registry, ctx, trace, "test-model", False, "medium")
    assert not getattr(slot, "_round_prologue", None), "no retained answer: nothing read, nothing carried"
    loop._replace_delivery_candidate(registry, ctx, trace, "complete answer", control="candidate")
    loop._prepare_post_tool_budget_context(registry, ctx, trace, "test-model", False, "medium")
    with round_window(slot):
        assert "prologue.delivery_evidence" in round_receipt()["host_steps"]["sections_ms"]
    start = {"total": 7000, "restore.tools": 5000}
    slot._round_prologue = {"sections_ms": dict(start), "sections_cpu_ms": dict(start), "work": {}}  # a start's
    loop._prepare_post_tool_budget_context(registry, ctx, trace, "test-model", False, "medium")
    for kind in ("sections_ms", "sections_cpu_ms"):  # one receipt: the start's sections and the read's, totals summed
        merged = slot._round_prologue[kind]
        assert merged["restore.tools"] == 5000 and "delivery_evidence" in merged and merged["total"] >= 7000, merged
    with round_window(slot):
        sections = round_receipt()["host_steps"]["sections_ms"]
    assert {"prologue.restore.tools", "prologue.delivery_evidence"} <= set(sections) and sections["prologue"] >= 7000
    with round_window(slot):
        assert not any(name.startswith("prologue") for name in round_receipt()["host_steps"]["sections_ms"])


def test_round_blob_times_separate_write_phases_and_stay_in_their_round(tmp_path, monkeypatch):
    """Drive real call persistence with known per-operation delays, including failed lock entry and loose fallback."""
    import contextlib
    import errno
    from types import SimpleNamespace

    from ouroboros import context_timing, observability as obs, task_source_store as tss
    from ouroboros.llm_observability import round_receipt, round_window

    tick = 0

    def advance(ms):
        nonlocal tick
        tick += ms

    def clock():
        return tick / 1000

    monkeypatch.setattr(context_timing, "time", SimpleNamespace(perf_counter=clock, thread_time=clock))
    original_lock, original_connect = tss._writer_lock, tss._connect
    original_write, original_publish = tss._write_row, obs._publish_blob_file

    @contextlib.contextmanager
    def lock(path, **kw):
        if path.stem == "refused":
            advance(3)
            raise tss.ContainerLockBusy(errno.EAGAIN, "test container is busy")
        with original_lock(path, **kw) as deadline:
            advance(2)
            yield deadline
        advance(13)  # releasing the lock does not count as lock entry

    class Connection:
        def __init__(self, conn):
            self.conn = conn

        def __getattr__(self, name):
            return getattr(self.conn, name)

        def execute(self, sql, *args):
            advance({"BEGIN IMMEDIATE": 3, "COMMIT": 11}.get(sql, 0))
            return self.conn.execute(sql, *args)

        def close(self):
            advance(17)
            self.conn.close()

    def connect(*args, **kwargs):
        advance(5)
        return Connection(original_connect(*args, **kwargs))

    def write(*args, **kwargs):
        advance(7)
        return original_write(*args, **kwargs)

    def publish(*args, **kwargs):
        advance(23)
        return original_publish(*args, **kwargs)

    monkeypatch.setattr(tss, "_writer_lock", lock)
    monkeypatch.setattr(tss, "_connect", connect)
    monkeypatch.setattr(tss, "_write_row", write)
    monkeypatch.setattr(obs, "_publish_blob_file", publish)

    def keep(task, call):
        obs.persist_call(tmp_path, task_id=task, call_id=call, call_type="llm_response",
                         payload={"text": call}, keep_raw=False)

    with round_window():
        keep("task", "first")
        keep("task", "second")
        keep("refused", "third")
        # A write through the general storage API in the same window has no enclosing call-record span.
        tss.put_sources(tmp_path, "unrelated", [dict(path="bytes", data=b"unrelated", category="test", source_id="x")])
        with measured_sections():
            keep("other-window", "fourth")
            assert not any(key.startswith("blobs.") for key in section_spans()["sections_ms"])
            assert round_receipt() == {}
        sections = round_receipt()["host_steps"]["sections_ms"]
        assert {k: v for k, v in sections.items() if k.startswith("blobs.")} == {
            "blobs.lock": 7, "blobs.sql": 30, "blobs.commit": 22, "blobs.loose": 23}
        assert sections["llm_response.blobs"] == 142  # includes both connection closes and writer-lock exits
    with round_window():
        assert set(round_receipt()["host_steps"]["sections_ms"]) == {"total"}
    assert section_spans() == {}
