"""Plain-text contract for system Project lifecycle rows (owner bug report 2026-08-31).

A Project completion card in Main rendered as a huge H1 with a literal
``## Короткий вывод`` glued mid-line: the excerpt producer flattened newlines
while KEEPING markdown markers, the durable ``chat.jsonl`` row stored them raw
(only the live send stripped), history replayed raw text, and the client
rendered every system row as markdown. These tests pin the server half of the
contract: one shared stripper (``ouroboros.utils.strip_markdown``), strip
BEFORE flatten in the producer, no inherited markdown format on host-salvage
``terminal_incident`` rows, read-side normalization of old persisted rows
without rewriting the log, and VERBATIM live delivery (the bridge no longer
strips — live frame == durable row == history replay, owner D14). The client
render arm is pinned in ``web/tests/chat_plain_system_rows.test.js``.
"""

from __future__ import annotations

from tests import _dialogue as dialogue_test
from tests._dialogue import healthy_main_fixture  # noqa: F401 -- the "healthy_main" fixture

import asyncio
import json
import types
from types import SimpleNamespace

import pytest
from tests._store_shared import read_result

MARKDOWN_RESULT = (
    "# Report title\n\n## Short conclusion\n\nBody with `inline code` and **bold**."
)
PLAIN_EXCERPT = "Report title Short conclusion Body with inline code and bold."


def test_completion_excerpt_strips_markers_before_flattening_newlines():
    """RO6: flatten-first would glue ``##`` mid-line where the line-anchored
    heading pattern (and every renderer) can no longer treat it as markup —
    exactly the owner's screenshot symptom."""
    from ouroboros.project_dialogue import _completion_excerpt

    excerpt = _completion_excerpt({"summary": MARKDOWN_RESULT})
    assert excerpt == PLAIN_EXCERPT
    for marker in ("#", "**", "`"):
        assert marker not in excerpt
    # The naive flatten-then-strip order would have produced this glued form.
    assert "## Short conclusion" not in excerpt


def test_completion_excerpt_leaves_plain_text_untouched():
    from ouroboros.project_dialogue import _completion_excerpt

    assert _completion_excerpt({"result": "Release shipped."}) == "Release shipped."


def test_completion_excerpt_strip_applies_before_length_cap():
    from ouroboros.project_dialogue import _completion_excerpt

    long_plain = "word " * 100  # 500 chars once flattened
    excerpt = _completion_excerpt({"summary": "## Heading\n" + long_plain})
    assert excerpt.startswith("Heading word")
    assert len(excerpt) <= 240
    assert excerpt.endswith("…")


def test_completion_summary_event_text_is_plain_and_fully_normalized(
    tmp_path, monkeypatch,
):
    from ouroboros.project_dialogue import enqueue_project_completion_summary
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.utils import strip_markdown

    project = create_project(tmp_path, "launch", name="Launch 🚀")
    bind_task_to_project(
        tmp_path, "root-project", project["id"], project["chat_id"],
        origin={"absent": "system"},
    )
    queued = []

    def _enqueue(_root, event, **_kwargs):
        queued.append(dict(event))
        return True

    monkeypatch.setattr(
        "supervisor.terminal_delivery.enqueue_terminal_delivery", _enqueue,
    )
    ctx = types.SimpleNamespace(DRIVE_ROOT=tmp_path)
    root = {
        "id": "root-project", "project_id": "launch",
        "title": "Ship release", "chat_id": project["chat_id"],
    }
    result = {
        "task_id": "root-project", "status": "completed",
        "project_id": "launch", "title": "Ship release",
        "result": MARKDOWN_RESULT,
    }
    done = {"status": "completed", "outcome_axes": {"execution": {"status": "ok"}}}

    assert enqueue_project_completion_summary(
        ctx.DRIVE_ROOT, {"status": "completed"}, "root-project", root, result, done,
    ) is True
    assert queued[0]["text"] == "Launch 🚀 › Ship release · Done"
    # The model's own answer already lives in the room this row points at, so Main states the outcome; its Project
    # reference is the way in (owner 17.10: no sentence promising what only the capsule does), never a cut of the bytes.
    assert PLAIN_EXCERPT not in queued[0]["text"]
    for marker in ("#", "**", "`"):
        assert marker not in queued[0]["text"]
    # RO4 convergence: the producer already normalized, so the verbatim live
    # delivery and the durable row carry the same fully-plain text (stripping
    # the producer's output again is an identity).
    assert strip_markdown(queued[0]["text"]) == queued[0]["text"]
    # Structural fields stay intact next to the plain text.
    assert queued[0]["progress_meta"]["target_label"] == "Launch 🚀 › Ship release"
    assert queued[0]["system_type"] == "project_completion_summary"


@pytest.mark.parametrize("carrier", ["event", "task", "done"])
def test_direct_project_completion_stays_in_its_room(tmp_path, monkeypatch, carrier):
    from ouroboros.project_dialogue import enqueue_project_completion_summary
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "room", name="Room")
    rows = {
        "event": {"status": "completed"},
        "task": {"id": "conversation", "project_id": "room", "chat_id": project["chat_id"]},
        "result": {"status": "completed", "project_id": "room", "result": "Ordinary answer"},
        "done": {"status": "completed"},
    }
    rows[carrier]["_is_direct_chat"] = True
    queued = []
    monkeypatch.setattr("supervisor.terminal_delivery.enqueue_terminal_delivery",
                        lambda _root, event: queued.append(event) or True)
    assert enqueue_project_completion_summary(
        tmp_path, rows["event"], "conversation", rows["task"], rows["result"], rows["done"],
    ) is False
    assert not queued


def test_host_salvage_terminal_incident_drops_inherited_markdown_format(tmp_path):
    """RO9: the fixed host-salvage receipt must not inherit ``format:
    "markdown"`` from the completed-answer base event; the completed paths
    keep it (bug report #7: markdown system rows still render rich)."""
    from supervisor.terminal_delivery import project_terminal_result_event

    raw = "## Salvage heading\nRAW PATCH " * 20
    base = {
        "type": "send_message", "chat_id": 7, "task_id": "terminal-a",
        "text": raw, "format": "markdown",
    }
    host = project_terminal_result_event(
        tmp_path, {"chat_id": 7}, "terminal-a",
        result_text=raw, terminal_origin="host_salvage", base_event=dict(base),
    )
    assert host["system_type"] == "terminal_incident"
    assert "format" not in host

    model = project_terminal_result_event(
        tmp_path, {"chat_id": 7}, "terminal-a",
        result_text=raw, terminal_origin="model_final", base_event=dict(base),
    )
    assert model["format"] == "markdown"

    legacy = project_terminal_result_event(
        tmp_path, {"chat_id": 7}, "terminal-a",
        result_text=raw, terminal_origin=None, base_event=dict(base),
    )
    assert legacy["format"] == "markdown"

    # A host NOTICE is not salvage: its own words are the answer, and its
    # markdown must survive or the host's own code spans render escaped.
    notice = project_terminal_result_event(
        tmp_path, {"chat_id": 7}, "terminal-a",
        result_text=raw, terminal_origin="host_notice", base_event=dict(base),
    )
    assert notice["format"] == "markdown"
    assert notice["role"] == "system"
    assert "system_type" not in notice
    assert notice["text"] == raw


def test_history_normalizes_old_project_rows_on_read_without_rewriting_log(tmp_path, healthy_main):
    """Bug report #10: rows persisted BEFORE the producer stripped markdown are
    normalized on read; ``chat.jsonl`` stays byte-identical; only the two
    Project lifecycle types are touched (assistant markdown and other system
    types replay verbatim)."""
    from ouroboros.gateway.history import make_chat_history_endpoint

    logs = tmp_path / "logs"
    logs.mkdir(parents=True)
    old_project_text = "Launch › Ship · Completed\n## Short conclusion\n**bold** `code`"
    rows = (
        {
            "ts": "2026-08-21T00:00:01Z", "direction": "system", "chat_id": 1,
            "type": "project_started", "task_id": "root-project",
            "project_id": "launch", "project_name": "Launch",
            "target_label": "Launch › Ship",
            "text": "# Launch › Ship · Started",
        },
        {
            "ts": "2026-08-21T00:00:02Z", "direction": "system", "chat_id": 1,
            "type": "project_completion_summary", "task_id": "root-project",
            "project_id": "launch", "project_name": "Launch",
            "target_label": "Launch › Ship", "status": "completed",
            "text": old_project_text,
        },
        {
            "ts": "2026-08-21T00:00:03Z", "direction": "out", "chat_id": 1,
            "format": "markdown", "text": "## Assistant heading stays markdown",
        },
        {
            "ts": "2026-08-21T00:00:04Z", "direction": "system", "chat_id": 1,
            "type": "cancel_receipt", "task_id": "root-project",
            "text": "⚠️ Task cancelled. Below is the preserved text.\n\n## Verbatim heading",
        },
    )
    chat_path = logs / "chat.jsonl"
    chat_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    (logs / "progress.jsonl").write_text("", encoding="utf-8")
    before = chat_path.read_bytes()

    endpoint = make_chat_history_endpoint(tmp_path)
    payload = json.loads(
        asyncio.run(endpoint(SimpleNamespace(query_params={"chat_id": "1"}))).body
    )
    by_type = {row.get("system_type"): row for row in payload["messages"] if row.get("role") == "system"}

    started = by_type["project_started"]
    assert started["text"] == "Launch › Ship · Started"
    assert started["markdown"] is False

    completion = by_type["project_completion_summary"]
    assert completion["text"] == "Launch › Ship · Completed\nShort conclusion\nbold code"
    assert completion["markdown"] is False
    for marker in ("#", "**", "`"):
        assert marker not in completion["text"]
    # Structural fields survive normalization untouched.
    assert completion["project_id"] == "launch"
    assert completion["project_name"] == "Launch"
    assert completion["target_label"] == "Launch › Ship"
    assert completion["status"] == "completed"

    # Only the two lifecycle types are normalized: the cancel_receipt salvage
    # stays verbatim (owner D14) and the assistant markdown row is untouched.
    receipt = by_type["cancel_receipt"]
    assert "## Verbatim heading" in receipt["text"]
    assistant = next(row for row in payload["messages"] if row.get("role") == "assistant")
    assert assistant["text"] == "## Assistant heading stays markdown"
    assert assistant["markdown"] is True

    # The durable rows were read, never rewritten: the cutover moved the chain file's exact bytes into
    # the frozen archive, and the store holds every line as written.
    from tests._dialogue import lines
    assert b"".join(path.read_bytes() for path in sorted((tmp_path / "archive").glob("chat_*.jsonl"))) == before
    assert lines(tmp_path) == [json.dumps(row, ensure_ascii=False) for row in rows]


def test_strip_markdown_is_the_single_shared_stripper():
    """RO8: the excerpt producer and history's read-side normalization share
    ONE stripper; the live bridge no longer strips AT ALL (verbatim delivery,
    owner D14) so a divergent second copy cannot reappear there."""
    import inspect

    from ouroboros.utils import strip_markdown
    from supervisor import message_bus

    assert "strip_markdown" not in inspect.getsource(message_bus)
    # Idempotent on its own output for the bug-report fixture: normalizing an
    # already-normalized producer row cannot change it.
    once = strip_markdown(MARKDOWN_RESULT)
    assert strip_markdown(once) == once


def test_strip_markdown_keeps_the_underscores_of_paths_and_file_names():
    """Issue #7051: a whitespace-delimited path or file name is a token, not
    prose — the emphasis rules read its underscore pairs as ``_em_``/``__bold__``
    markup and the served row said ``src/_init_.py`` where the stored row said
    ``src/__init__.py``. The Windows temp folder of the paging test lost its
    trailing underscore the same way (``_temp\\ob-v887dfw_.noindex`` served as
    ``temp\\ob-v887dfw.noindex``), so a path a person copies may not exist.
    Every case here is byte-identical through the stripper, and idempotent."""
    from ouroboros.utils import strip_markdown

    cases = (
        "see src/__init__.py",
        "/home/u/__pycache__/x",
        "/Users/me/_work/my_project_/x.txt",
        "/Users/me/*draft*/a.md",
        "__init__.py on its own",
        r"saved at _temp\ob-v887dfw_.noindex",
    )
    for text in cases:
        assert strip_markdown(text) == text, text
        assert strip_markdown(strip_markdown(text)) == text, text
    # A path rides beside legitimate markers: the markers strip, the path stays.
    mixed = {
        "keep **bold** beside src/__init__.py": "keep bold beside src/__init__.py",
        "run `pytest src/__init__.py` now": "run pytest src/__init__.py now",
    }
    for text, expected in mixed.items():
        assert strip_markdown(text) == expected, text
        assert strip_markdown(expected) == expected, text


def test_strip_markdown_still_strips_the_emphasis_outside_paths():
    """The guard of #7051: the path hold covers path tokens only. The markers
    the shared stripper exists for still strip around and away from them, and
    an ordinary ``snake_case`` word was never emphasis to begin with."""
    from ouroboros.utils import strip_markdown

    assert strip_markdown("**bold** *italic* _em_ ~~strike~~") == "bold italic em strike"
    assert strip_markdown("# Title\n- item src/x.py") == "Title\n• item src/x.py"
    assert strip_markdown("the my_project_name file") == "the my_project_name file"


def test_strip_markdown_leaves_a_literal_placeholder_sequence_verbatim():
    """Review advisory on #7051: the held-token placeholder is a private-use
    character sequence. An input that already carries one of those sequences
    next to a path token must not crash the restore with an unbounded index —
    the literal stays verbatim and the path stays whole."""
    from ouroboros.utils import strip_markdown

    text = "a\ue0007\ue001y src/__init__.py"
    assert strip_markdown(text) == text


def test_cancel_receipt_rides_verbatim_live_durable_and_on_replay(
    monkeypatch, tmp_path,
):
    """Owner D14 + sol review: a cancel_receipt with raw markdown markers is
    delivered VERBATIM through the real ``send_with_budget`` — the live WS
    frame, the durable ``chat.jsonl`` row, and the history replay carry
    byte-equal text (the client renders all three as escaped plain text)."""
    import supervisor.message_bus as message_bus
    from ouroboros.gateway.history import make_chat_history_endpoint

    bridge = message_bus.LocalChatBridge({})
    frames = []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(
        message_bus, "load_state", lambda: {"session_id": "s-1", "owner_id": 7},
    )
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)

    verbatim = (
        "⚠️ Task t-1 was stopped. Below is the last persisted intermediate "
        "model message, preserved WITHOUT review.\n\n"
        "## Heading\n**bold** and `code` and an unclosed `backtick"
    )
    message_bus.send_with_budget(
        1, verbatim, task_id="t-1", role="system", system_type="cancel_receipt",
    )

    live = next(frame for frame in frames if frame.get("type") == "chat")
    assert live["content"] == verbatim
    assert live["markdown"] is False
    assert live["role"] == "system"
    assert live["system_type"] == "cancel_receipt"

    rows = dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
    durable = next(row for row in rows if row.get("type") == "cancel_receipt")
    assert durable["text"] == verbatim

    endpoint = make_chat_history_endpoint(tmp_path)
    payload = json.loads(
        asyncio.run(endpoint(SimpleNamespace(query_params={"chat_id": "1"}))).body
    )
    replayed = next(
        row for row in payload["messages"]
        if row.get("system_type") == "cancel_receipt"
    )
    assert replayed["text"] == verbatim
    assert replayed["markdown"] is False


def _parity_cases():
    import pathlib

    fixture = pathlib.Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures" / "outcome_phase_parity.json"
    return json.loads(fixture.read_text(encoding="utf-8"))["cases"]


def test_host_status_phase_mirrors_the_browser_over_the_shared_fixture():
    """S5-03: one status-word family. The same fixture is read by
    ``web/tests/reason_detail.test.js``, so a divergence between the browser's
    severity fold and the host's durable label fails on both sides."""
    from ouroboros.project_dialogue import _completion_verdict, completion_status_label, outcome_phase

    cases = _parity_cases()
    assert len(cases) >= 10
    for case in cases:
        record = case["record"]
        assert outcome_phase(record, {}) == case["phase"], case["name"]
        assert completion_status_label(record, {}) == case["headline"], case["name"]
        # The event frame is the other half of the same merge: a record read
        # from the task_done event alone must resolve identically.
        assert outcome_phase({}, record) == case["phase"], case["name"]
        # Stopped always says why, unless a person stopped it: a cut-off never loses its cause with the red.
        persons_stop = (record.get("status") in {"cancelled", "cancel_requested"}
                        or record.get("reason_code") == "owner_requested_finalization")
        assert case["phase"] != "cancelled" or persons_stop or _completion_verdict(record, {}), case["name"]


def test_host_status_phase_folds_the_legacy_partial_result_status_to_a_warning():
    """The browser already shows a warning here (the gateway normalizes axes on
    read); the host label used to agree only by accident, through a 'partial'
    member of its own degraded set."""
    from ouroboros.project_dialogue import completion_status_label, outcome_phase

    legacy = {"status": "completed", "result_status": "partial"}
    assert outcome_phase(legacy, {}) == "warn"
    assert completion_status_label(legacy, {}) == "Done with warnings"


def test_owner_requested_stop_is_done_on_the_host_row_too():
    from ouroboros.project_dialogue import _completion_verdict, completion_status_label

    stopped = {
        "status": "completed", "reason_code": "owner_requested_finalization",
        "outcome_axes": {"execution": {"status": "best_effort"}},
    }
    assert completion_status_label(stopped, {}) == "Done"
    assert _completion_verdict(stopped, {}) == ""


A4_DECISION = {
    "status": "finalized_unaccepted",
    "reason": "review_degraded",
    "rationale": "Acceptance reviewers did not reach a valid quorum.",
}


def _a4_result(**overrides):
    result = {
        "task_id": "root-project", "status": "completed", "reason_code": "final_message",
        "project_id": "launch", "title": "Ship release", "result": "Release shipped.",
        "outcome_axes": {
            "execution": {"status": "ok"},
            "review": {"status": "degraded", "acceptance_decision": dict(A4_DECISION)},
        },
    }
    result.update(overrides)
    return result


def test_the_task_summary_row_carries_reason_detail_only_when_there_is_a_cause(tmp_path):
    """C6 (w): the durable row's ``reason_detail`` equals the renderer's own clause
    when a cause exists, and the key is ABSENT when the verdict is empty — an
    always-written empty key would be a claim of its own."""
    from ouroboros.project_dialogue import _completion_verdict, append_terminal_task_projection

    root = {"id": "root-project", "project_id": "launch", "title": "Ship release", "chat_id": 1}
    clean = _a4_result(outcome_axes={"execution": {"status": "ok"}, "review": {"status": "skipped"}})
    assert _completion_verdict(clean, {}) == ""
    assert append_terminal_task_projection(tmp_path, "root-project", root, clean,
                                           {"status": "completed", "outcome_axes": clean["outcome_axes"]})
    rows = dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
    (projection,) = [row for row in rows if row.get("summary_kind") == "terminal_root_projection"]
    assert projection["outcome"] == "Done" and "reason_detail" not in projection
    # The other direction: a non-clean result writes the renderer's own clause, byte-identical.
    warn = _a4_result()
    root_warn = {**root, "id": "root-project-warn"}
    assert append_terminal_task_projection(tmp_path, "root-project-warn", root_warn, warn,
                                           {"status": "completed", "outcome_axes": warn["outcome_axes"]})
    rows = dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
    warned = [row for row in rows if row.get("summary_kind") == "terminal_root_projection"][-1]
    assert warned["reason_detail"] == _completion_verdict(warn, {}) != ""


def test_host_verdict_states_an_unaccepted_acceptance_decision_in_its_own_words():
    """S5-04: a warning caused by REVIEW used to be explained by the execution
    reason that happened to sit beside it (``Reason: final_message``), which
    named the delivery step rather than the cause. The decision's own typed
    reason now speaks, through the one shared table."""
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES, _completion_verdict

    verdict = _completion_verdict(_a4_result(), {})
    assert verdict == TASK_CAUSE_PHRASES["review_degraded"]
    assert not verdict.endswith("..")
    # The stored reviewer rationale stays in the card, task_results and Logs:
    # the row carries one sentence, and never the machine words beside it.
    assert "quorum" not in verdict and "finalized_unaccepted" not in verdict


def test_host_verdict_keeps_the_execution_reason_when_acceptance_was_reached():
    from ouroboros.project_dialogue import _completion_verdict

    accepted = _a4_result(outcome_axes={
        "execution": {"status": "ok"},
        "review": {"status": "pass", "acceptance_decision": {"status": "accepted"}},
    })
    assert _completion_verdict(accepted, {}) == ""
    assert _completion_verdict({"status": "completed"}, {}) == ""
    # A hard failure explains itself by its execution reason, not by a decision.
    # The custody debt this row names is one the row STILL owes: since owner item
    # spam B that code is rendered only while delegated_runs_unreconciled is
    # non-empty (see tests/test_terminal_truth_projection_p5.py), so the fixture
    # carries the debt it claims.
    assert _completion_verdict(
        _a4_result(status="failed", reason_code="delegated_custody_unreconciled",
                   delegated_runs_unreconciled=["run-a1"],
                   outcome_axes={"execution": {"status": "failed"},
                                 "review": {"acceptance_decision": dict(A4_DECISION)}}),
        {},
    ) == "Some delegated work was never reconciled."


def test_the_stored_reviewer_rationale_never_reaches_the_row(tmp_path):
    """The rationale is free reviewer text up to 500 characters, with newlines
    and markdown markers. It belongs where the full copy lives — the card, the
    task result and Logs — and the row carries the one table sentence."""
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES, _completion_verdict
    from ouroboros.task_results import write_task_result

    rationale = "## Verdict\n\nThe **tests** never ran with `pytest`. " * 12
    noisy = _a4_result(outcome_axes={
        "execution": {"status": "ok"},
        "review": {"status": "degraded", "acceptance_decision": {
            "status": "revision_requested", "reason": "evidence_refresh",
            "rationale": rationale,
        }},
    })
    verdict = _completion_verdict(noisy, {})
    assert verdict == TASK_CAUSE_PHRASES["evidence_refresh"]
    for marker in ("#", "**", "`", "\n", "pytest"):
        assert marker not in verdict

    # The complete text stays resolvable: the decision the row points at keeps
    # the rationale the row no longer prints (BIBLE P1 — text or a pointer).
    fields = {key: value for key, value in noisy.items()
              if key not in {"task_id", "status"}}
    write_task_result(tmp_path, "root-project", "completed", **fields)
    stored = read_result(tmp_path, "root-project")
    decision = stored["outcome_axes"]["review"]["acceptance_decision"]
    assert decision["reason"] == "evidence_refresh"
    assert "never ran with" in decision["rationale"]


def test_host_verdict_states_no_cause_for_a_decision_without_a_typed_reason():
    """A status word is not a cause, and the collapsed status is already the
    headline; a historical decision without a reason therefore says nothing."""
    from ouroboros.project_dialogue import _completion_verdict

    bare = _a4_result(outcome_axes={
        "execution": {"status": "degraded"},
        "review": {"status": "degraded", "acceptance_decision": {"status": "revision_requested"}},
    })
    assert _completion_verdict(bare, {}) == ""


def test_host_verdict_leads_both_lifecycle_rows(tmp_path, monkeypatch):
    """The verdict must reach the owner where the owner looks: the Main row's
    second line and the Project thread's terminal row."""
    from ouroboros.project_dialogue import (
        append_terminal_task_projection, enqueue_project_completion_summary,
    )
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "launch", name="Launch 🚀")
    bind_task_to_project(
        tmp_path, "root-project", project["id"], project["chat_id"],
        origin={"absent": "system"},
    )
    queued = []
    monkeypatch.setattr(
        "supervisor.terminal_delivery.enqueue_terminal_delivery",
        lambda _root, event, **_kwargs: queued.append(dict(event)) or True,
    )
    root = {
        "id": "root-project", "project_id": "launch",
        "title": "Ship release", "chat_id": project["chat_id"],
    }
    result = _a4_result()
    done = {"status": "completed", "outcome_axes": result["outcome_axes"]}

    assert enqueue_project_completion_summary(
        tmp_path, {"status": "completed"}, "root-project", root, result, done,
    ) is True
    assert queued[0]["text"] == (
        "Launch 🚀 › Ship release · Done with warnings\n"
        "The reviewers did not reach a verdict on this answer."
    )
    assert "final_message" not in queued[0]["text"]
    assert "Release shipped." not in queued[0]["text"]

    ordinary = _a4_result(
        reason_code="budget_exhausted",
        outcome_axes={"execution": {"status": "degraded"}},
    )
    assert enqueue_project_completion_summary(
        tmp_path, {"status": "completed"}, "root-project", root, ordinary,
        {"status": "completed", "outcome_axes": ordinary["outcome_axes"]},
    ) is True
    assert queued[1]["text"] == (
        "Launch 🚀 › Ship release · Done with warnings\n"
        "The task ran out of budget before it could finish cleanly."
    )

    assert append_terminal_task_projection(tmp_path, "root-project", root, result, done)
    rows = dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
    projection = next(row for row in rows if row.get("summary_kind") == "terminal_root_projection")
    assert projection["text"] == (
        "Done with warnings. Root task root-project. "
        "The reviewers did not reach a verdict on this answer."
    )
    # C6: the same clause rides the row as a FIELD for transports with no card,
    # exactly as the renderer composed it, and only when there is a cause.
    assert projection["reason_detail"] == "The reviewers did not reach a verdict on this answer."
    assert "final_message" not in projection["text"]
    # The room is the project and result_ref is the reader, so neither the id
    # soup nor a tool name has to be spelled into owner-visible prose.
    assert "get_task_result" not in projection["text"]
    assert projection["reason_code"] == "final_message"
    assert projection["project_id"] == "launch"
    assert projection["result_ref"]["reader"] == "get_task_result"
    assert projection["outcome"] == "Done with warnings"


def test_host_verdict_and_the_card_line_compose_the_same_sentence():
    """The shared fixture is the only place the two languages agree; a clause
    present there must be produced by the host verdict as well."""
    from ouroboros.project_dialogue import _completion_verdict

    for case in _parity_cases():
        clause = case.get("acceptance_clause") or ""
        if "acceptance_clause" in case:
            assert _completion_verdict(case["record"], {}) == clause, case["name"]


def test_terminal_row_of_an_earlier_record_with_a_depth_verdict_reads_like_any_other(tmp_path):
    """An earlier version kept a ``depth`` verdict of the whole tree in this block. Nobody reads it, and a record
    that still carries one shows the ordinary row."""
    from ouroboros.project_dialogue import append_terminal_task_projection

    task = {"id": "swarm-root", "chat_id": 3, "role": "root"}
    result = {
        "task_id": "swarm-root", "status": "completed", "result": "Shipped.",
        "outcome_axes": {"execution": {"status": "ok"}},
        "swarm_efficiency": {
            "subagent_count": 3,
            "depth": {
                "requested_depth": 2, "permitted_depth": 4, "attempted_depth": 2,
                "achieved_depth": 2, "status": "achieved", "host_visible_only": True,
            },
        },
    }
    done = {"chat_id": 3, "status": "completed", "outcome_axes": result["outcome_axes"]}
    assert append_terminal_task_projection(tmp_path, "swarm-root", task, result, done)

    flat = {"id": "flat-root", "chat_id": 3, "role": "root"}
    flat_result = {**result, "task_id": "flat-root", "swarm_efficiency": {"subagent_count": 3}}
    assert append_terminal_task_projection(tmp_path, "flat-root", flat, flat_result, done)

    rows = {
        json.loads(line)["task_id"]: json.loads(line)
        for line in dialogue_test.log_text(tmp_path / "logs" / "chat.jsonl").splitlines()
        if line.strip()
    }
    # The row states the outcome and the lineage, not a nesting audit.
    assert rows["swarm-root"]["text"] == "Done. Root task swarm-root."
    assert "Depth" not in rows["swarm-root"]["text"]
    assert "Depth" not in rows["flat-root"]["text"]
    assert result["swarm_efficiency"]["depth"]["requested_depth"] == 2
    for marker in ("#", "**", "`"):
        assert marker not in rows["swarm-root"]["text"]


def test_a_host_salvage_row_is_never_a_bare_headline_and_reason(tmp_path):
    """Owner item I26: a blank ending over applied work.

    ``result`` ALREADY held the salvaged text, so the row had the bytes and
    published only a headline plus a reason code. The row now labels those
    bytes, states its execution cause, and keeps pointing at the untruncated
    copy; the markdown contract of this module still holds over the label.
    """
    from ouroboros.project_dialogue import (
        SALVAGE_EXCERPT_LABEL, append_terminal_task_projection,
    )

    salvage = "## Applied\nRewrote the atlas builder and reran the suite."
    task = {"id": "salvaged-root", "chat_id": 3, "role": "root"}
    result = {
        "task_id": "salvaged-root", "status": "failed", "result": salvage,
        "terminal_origin": "host_salvage", "reason_code": "context_overflow",
        "outcome_axes": {"execution": {"status": "failed"}},
    }
    done = {"chat_id": 3, "status": "failed", "outcome_axes": result["outcome_axes"]}
    assert append_terminal_task_projection(tmp_path, "salvaged-root", task, result, done)

    row = next(
        json.loads(line)
        for line in dialogue_test.log_text(tmp_path / "logs" / "chat.jsonl").splitlines()
        if line.strip()
    )
    assert row["outcome"] == "Stopped"
    assert (
        f"{SALVAGE_EXCERPT_LABEL}: Applied Rewrote the atlas builder and reran the suite."
        in row["text"]
    )
    # The execution cause is the rail's owner sentence (TASK_CAUSE_PHRASES); the code stays on the result.
    assert "The task outgrew its context before it could finish cleanly." in row["text"]
    assert "context_overflow" not in row["text"]
    assert "get_task_result" not in row["text"]
    for marker in ("#", "**", "`"):
        assert marker not in row["text"]


def test_a_cancelled_salvage_keeps_bytes_or_a_pointer_in_the_main_row(tmp_path, monkeypatch):
    """The stop receipt is not in Main, so Main may not be reduced to a label.

    The receipt is delivered to the task's OWN lineage chat (a project root's is
    the project room). Reducing every receipted row to a bare label therefore
    stripped the Main summary of the bytes AND of its only pointer, which is
    strictly less than the plain invitation it replaced. Main keeps the labelled
    excerpt; where the receipt really did land in the row's chat, the label
    keeps the invitation beside it.
    """
    from ouroboros.project_dialogue import (
        SALVAGE_EXCERPT_LABEL, enqueue_project_completion_summary,
    )
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "salvage", name="Salvage Project")
    bind_task_to_project(
        tmp_path, "salvage-root", project["id"], project["chat_id"],
        origin={"absent": "system"},
    )
    queued = []
    monkeypatch.setattr(
        "supervisor.terminal_delivery.enqueue_terminal_delivery",
        lambda _root, event, **_kwargs: queued.append(dict(event)) or True,
    )
    task = {"id": "salvage-root", "chat_id": project["chat_id"],
            "project_id": project["id"], "title": "Stopped task"}
    result = {
        **task, "task_id": "salvage-root", "status": "cancelled",
        "reason_code": "owner_requested_cancel", "result": "Rewrote the atlas builder. " * 20,
        "terminal_origin": "host_salvage",
        "cancel_receipt": {
            "delivery_id": "cancel:salvage-root:1", "delivered_chat_id": project["chat_id"],
        },
    }
    done = {"status": "cancelled", "reason_code": "owner_requested_cancel"}

    assert enqueue_project_completion_summary(
        tmp_path, {}, "salvage-root", task, result, done,
    ) is True
    text = queued[0]["text"]
    assert f"{SALVAGE_EXCERPT_LABEL}: Rewrote the atlas builder." in text
    # The bytes, then the row's Project reference as the way back to the full copy (no invitation sentence).
    assert text.endswith("…") and "Open the Project" not in text

    # A root whose own lineage chat IS Main: there the receipt is a real second
    # copy, so the label stands alone.
    queued.clear()
    main_bound = {**task, "chat_id": 1}
    main_result = {
        **result, "chat_id": 1,
        "cancel_receipt": {"delivery_id": "cancel:salvage-root:1", "delivered_chat_id": 1},
    }
    assert enqueue_project_completion_summary(
        tmp_path, {}, "salvage-root", main_bound, main_result, done,
    ) is True
    assert queued[0]["text"].endswith(f"{SALVAGE_EXCERPT_LABEL}.")
