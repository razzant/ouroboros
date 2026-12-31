"""Regression tests for delivery_facts.note_delivery_facts (issue #6880).

The facts sentence after one-shot facts names only the carried summary/told/about_work,
asks silent=true whenever the finish was silent (even with nothing carried), and never
loses the extra sentence when line is empty. owe_revision is untouched: the facts door
sets finalization_control to FACTS_NOTED_CONTROL, never owner_revision_required.
"""

from types import SimpleNamespace

import ouroboros.loop as loop
from ouroboros.delivery_facts import (
    FACTS_NOTED_CONTROL,
    FACTS_NOTED_LINE,
    FACTS_NOTED_QUIET,
    note_delivery_facts,
)


def _mk(selected=None, quiet=False, control_episode_seen=False):
    candidate = SimpleNamespace(
        quiet=quiet,
        finalization_control=None,
        control_episode_seen=control_episode_seen,
    )
    ctx = SimpleNamespace(
        _delivery_candidate=candidate,
        _completion_selected=dict(selected or {}),
        _delivery_control_required=True,
    )
    return candidate, ctx


def _call(monkeypatch, selected=None, quiet=False, line=FACTS_NOTED_LINE, control_episode_seen=False):
    appended, published = [], []
    monkeypatch.setattr(
        loop, "_append_or_merge_user_message", lambda messages, text: appended.append(text))
    monkeypatch.setattr(
        loop, "_publish_delivery_candidate", lambda tools, candidate, trace: published.append(candidate))
    candidate, ctx = _mk(selected, quiet, control_episode_seen)
    tools = SimpleNamespace(_ctx=ctx)
    note_delivery_facts(tools, SimpleNamespace(messages=[]), {}, line=line)
    return candidate, ctx, appended, published


# --- carried field naming: only carried fields are named -------------------------

def test_carried_summary_names_only_summary(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "wake_summary": "S1",
    })
    assert appended == ["Your next answer needs no separate selection: write the whole answer. "
                        "A plain answer drops the summary your finish_task carried; to keep them, give the whole answer in finish_task with values that fit it."]


def test_carried_told_names_only_told(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "told": "T1",
    })
    assert appended == ["Your next answer needs no separate selection: write the whole answer. "
                        "A plain answer drops the told your finish_task carried; to keep them, give the whole answer in finish_task with values that fit it."]


def test_carried_about_work_names_only_about_work(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "about_work_task_id": "A1",
    })
    assert appended == ["Your next answer needs no separate selection: write the whole answer. "
                        "A plain answer drops the about_work your finish_task carried; to keep them, give the whole answer in finish_task with values that fit it."]


def test_carried_summary_and_told_names_both(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "wake_summary": "S1", "told": "T1",
    })
    assert appended == ["Your next answer needs no separate selection: write the whole answer. "
                        "A plain answer drops the summary, told your finish_task carried; to keep them, give the whole answer in finish_task with values that fit it."]


def test_carried_fold_read_names_only_fold_read(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "fold_read": True,
    })
    assert appended == ["Your next answer needs no separate selection: write the whole answer. "
                        "A plain answer drops the fold_read your finish_task carried; to keep them, give the whole answer in finish_task with values that fit it."]


def test_carried_swarm_comparison_names_only_swarm_comparison(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "swarm_comparison": "alpha_vs_beta",
    })
    assert appended == ["Your next answer needs no separate selection: write the whole answer. "
                        "A plain answer drops the swarm_comparison your finish_task carried; to keep them, give the whole answer in finish_task with values that fit it."]


def test_carried_none_adds_no_extra(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={"action": "finish"})
    assert appended == ["Your next answer needs no separate selection: write the whole answer."]


def test_non_finish_adds_no_extra(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={"action": "stop", "wake_silent": True})
    assert appended == ["Your next answer needs no separate selection: write the whole answer."]


# --- silent=true is asked whenever the finish was silent --------------------------

def test_silent_with_carried_asks_silent_true(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "wake_summary": "S1", "wake_silent": True,
    })
    text = appended[0]
    assert "silent=true" in text
    assert text.index("summary") < text.index("silent=true")


def test_silent_without_carried_adds_no_extra(monkeypatch):
    """A bare silent finish adds no finish_task sentence; FACTS_NOTED_QUIET is enough. In real
    runs candidate.quiet is set from wake_silent (select_answer / forced_selection), so the
    quiet suffix rides on it, not on finish_silent alone."""
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "wake_silent": True,
    }, quiet=True)
    assert appended == [FACTS_NOTED_LINE + FACTS_NOTED_QUIET]


def test_quiet_and_silent_both_appear(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "wake_silent": True,
    }, quiet=True)
    text = appended[0]
    assert FACTS_NOTED_QUIET in text
    assert "silent=true" not in text, "nothing carried: no silent=true ask"


def test_bare_silent_empty_line_quiet_appends_quiet_only(monkeypatch):
    """line="" with a quiet candidate: the quiet suffix stands alone, leading space stripped,
    never dropped to [] (the focus_reply_refused caller reaches this with line="")."""
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "wake_silent": True,
    }, line="", quiet=True)
    assert appended == [FACTS_NOTED_QUIET.lstrip(" ")]


# --- extra sentence is not lost when line is empty --------------------------------

def test_extra_not_lost_when_line_empty(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "wake_summary": "S1", "wake_silent": True,
    }, line="")
    assert appended == ["A plain answer drops the summary your finish_task carried; to keep them, give the whole answer in finish_task with values that fit it, silent=true."]


def test_silent_extra_not_lost_when_line_empty(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "wake_silent": True,
    }, line="")
    assert appended == []


def test_line_empty_and_no_extra_appends_nothing(monkeypatch):
    _, _, appended, _ = _call(monkeypatch, selected={"action": "finish"}, line="")
    assert appended == []


# --- owe_revision unchanged: facts door sets noted control only -------------------

def test_owe_revision_unchanged_sets_noted_control(monkeypatch):
    candidate, ctx, appended, _ = _call(monkeypatch, selected={
        "action": "finish", "wake_summary": "S1", "wake_silent": True,
    })
    assert candidate.finalization_control == FACTS_NOTED_CONTROL
    assert candidate.finalization_control != "owner_revision_required"
    assert ctx._delivery_control_required is False
    assert appended, "the extra sentence was appended"
